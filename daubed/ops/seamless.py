"""Make Seamless: bring a rolled copy of the image into the border band, so
an arbitrary image tiles.

One pass works on one axis. Let `A` be the layer and `B = roll(A, half the
canvas)` along that axis (half unless Take from says otherwise, below).
`B`'s border region is `A`'s centre, so `B` is continuous across the
document border exactly where `A` is not. A weight that is 1 at the border
and ramps to 0 at `band` pixels inward picks `B` at the edge and `A` in the
interior, and the result tiles because the outer ring is `B` and `B` has no
discontinuity there. `B`'s own seam, down the middle, never appears: the
weight is 0 wherever `B` carries it.

**Both is the Horizontal pass and then the Vertical pass over its result,
never one pass rolled on both axes.** That last sentence above holds per
axis only. A copy rolled on both axes carries its horizontal seam (row
`h // 2`) through the left and right bands and its vertical seam through
the top and bottom ones, which is exactly where the copy is taken, so it
left four short seams in the band. Run in turn, each pass rolls on its own
axis and neither copy's seam meets a band. Measured on real textures with
Dither, the mean step across those four segments over the image's mean
interior step: 1.48 in one pass, 1.08 in turn (Smooth 0.85, Cut 0.94).

**What Both gave up, on Dither only**: one pass took the whole outer ring
from the copy, so both wraps joined exactly. In turn, the second pass
stipples the corners of the first one's border, and its two border lines
there see different thresholds. Where the side is a multiple of 8 that is
the band's ordinary dot pattern carried across the wrap; elsewhere the
pattern jumps phase there, for `band` pixels at each corner. Cut pins its
ends and Smooth weighs both sides alike, so neither has this.

**The honest trade, which the status tip repeats**: the outer `band` pixels
are replaced by content from elsewhere in the image (the centre, unless Take
from says otherwise). That is what makes it tile, and it is why `band` is a
parameter rather than a constant.

**Cut is the default.** Per tiled edge it finds the line through the band
along which `A` and `B` agree most (`core/seam.py`'s cheapest path over
their squared difference) and takes `B` outside it and `A` inside. A fixed
ramp crosses whatever is in the band, so Smooth ghosts a feature through its
neighbour and Dither stipples it; a cut goes round. Measured on real
textures, the band's mean pixel-to-pixel step over the two sources' own:
Dither 1.38 (added noise), Smooth 0.81 (blur), Cut 1.01.

- **The border pixel is always `B`**, which is what makes the result tile:
  the cut's depth is `1..band`, never 0.
- **Both ends of a cut sit at one depth**, the one where the strip's first
  and last rows together cost least. Those two rows are neighbours across
  the other axis's wrap, and cut at different depths they would take
  different sources in the same column, breaking a wrap the image may
  already have (the Horizontal pass's, when Both runs Vertical after it).
- **Scored on colour, never on indices**: premultiplied RGBA on truecolour,
  and on an indexed document the palette's RGBA with every transparent
  entry scored alike (`core/inpaint.indexed_scoring`).
- **The cut is global**, so a pass works its two cuts out once, on the first
  window asked of it, and every later window crops them. The memo is
  assigned only once complete: a build cancelled part-way is redone.
- **What that first window costs**, measured on Both: 42 ms at 2048 square
  and 90 ms at 5000 square at band 16, 190 ms and 440 ms at band 256, with
  a peak of 161 MiB at the largest. Every later window costs what a Dither
  window does. An Effect Brush stroke pays it once, on its first dab.

**Cut and Dither are what make this index-safe.** Each picks `A` or `B` per
pixel and never a third value, so the operation runs on an indexed document
with no refusal and no palette edit, the same doctrine `ops/pixelate.py` and
`ops/drop_shadow.py` already state. Dither thresholds the ramp through
`core/stamp.py`'s ordered Bayer matrix, anchored to document coordinates and
not to the write window: an anchor that moved with the region would make the
pattern crawl. On Both each pixel is still `A` at one position: itself, or
rolled on x, on y or on both.

**Take from: Best match rolls by the distance at which the image agrees
most with its own border**, per pass, instead of by half. A regular pattern
then stays in step across the seam: on brick crops it picks a whole number
of courses, where half inserts half-bricks. Measured on the same
textures, the two sources' disagreement in the band falls to a median 0.92
of the half offset's: 0.46 on a checkerboard, no gain on rock.

- **Allowed rolls are `band + 1 .. length - 1 - band`**, the same rule
  `max_band` encodes: the copy's own seam stays out of the band. Half is
  always among them.
- **Every roll is scored at once**: `sum w(x) (s(x) - s(x - d))^2` over the
  band, `w` the integer ramp, is a constant plus two circular correlations
  along the axis, so one pair of FFTs per line, taken in chunks of lines to
  bound memory. Floats that size are not exact, so the best 16 by (rounded
  score, distance from half, roll) and half itself are rescored in integers
  over the band strips, and the lowest by the same ordering wins. The pick
  therefore never scores worse than half, and a flat image gets half.
- **The search reads the whole image**, pass 1's whole result for pass 2,
  on the first window asked of it. Measured on Both at band 16: 60 ms at
  512 square, 0.6 s at 2048 square and 3 s at 5000 square (1.6 s and 5.7 s
  at band 256, where the exact rescoring is most of it), peak about 150 MiB.
  Every later window costs what it does on Centre. The preview pays it on
  its worker and can be cancelled part-way; an Effect Brush stroke pays it
  on its first dab, with no bar.
- **Centre stays the default.** A macro step recorded before the option
  existed has no value for it and takes the default, and it must replay as
  it did then.

`smooth` is a real lerp and is truecolour only. It lerps *premultiplied*
RGBA, because a band spanning a sprite's edge mixes a transparent pixel with
an opaque one, which is exactly the case straight alpha gets wrong. It
rounds back to bytes after each pass, so Both is exactly two runs. **It
runs over the band only, never the whole image at weight 0**: the
premultiplied round trip is lossy under partial alpha (380 of 480 interior
pixels of a random-alpha test image came back changed), and at 5000 square
the whole-image floats were 5 GB and 19 s.

Active layer only, like every other operation: a multi-layer document gets a
seamless active layer and untouched siblings.
"""

from __future__ import annotations

import numpy as np

from daubed.core.geometry import Rect
from daubed.core.history import commands
from daubed.core.inpaint import indexed_scoring
from daubed.core.options import ChoiceOption, IntOption, OptionState
from daubed.core.progress import check_cancelled
from daubed.core.seam import cheapest_path
from daubed.core.stamp import stipple_mask
from daubed.ops.base import CATEGORY_TEXTURE, MENU_EFFECTS, Availability, Operation
from daubed.ops.kernel import masked_candidate

DESCRIPTION = "Make Seamless"

BAND_RANGE = (1, 256)
DEFAULT_BAND = 16

BLEND_CUT = "cut"
BLEND_DITHER = "dither"
BLEND_SMOOTH = "smooth"
BLEND_CHOICES = (
    (BLEND_CUT, "Cut"),
    (BLEND_DITHER, "Dither"),
    (BLEND_SMOOTH, "Smooth"),
)
DEFAULT_BLEND = BLEND_CUT

SOURCE_CENTRE = "centre"
SOURCE_BEST = "best"
SOURCE_CHOICES = (
    (SOURCE_CENTRE, "Centre"),
    (SOURCE_BEST, "Best match"),
)
DEFAULT_SOURCE = SOURCE_CENTRE

#: How many of the fast search's best rolls are rescored exactly.
RESCORED = 16

#: Scoring values one chunk of the fast search holds: 8 MB as float64, and
#: a chunk makes a handful of arrays that size.
_SEARCH_CELLS = 1 << 20

AXIS_BOTH = "both"
AXIS_HORIZONTAL = "horizontal"
AXIS_VERTICAL = "vertical"
AXIS_CHOICES = (
    (AXIS_BOTH, "Both"),
    (AXIS_HORIZONTAL, "Horizontal"),
    (AXIS_VERTICAL, "Vertical"),
)

INDEXED_SMOOTH_UNAVAILABLE_REASON = (
    "Smooth blending needs colours between the two being mixed, which an "
    "indexed palette does not have. Cut and Dither take one or the other "
    "per pixel instead, so they use no index the image did not already have."
)

TOO_SMALL_REASON = (
    "This image is too small to make seamless: the band has to stay clear of "
    "the half-offset copy's own seam, which leaves no room here."
)


def max_band(size) -> int:
    """The largest band that keeps the half-offset copy's own seam out of it.

    `B`'s discontinuity sits between columns `w // 2 - 1` and `w // 2`, both
    at depth `w // 2 - 1` from their nearest edge. A band reaching that depth
    gives them a non-zero weight and stamps a faint copy of `A`'s border seam
    into the centre, so the limit is one short of it.
    """
    return min(size.w, size.h) // 2 - 1


def _passes(axis: str) -> tuple[str, ...]:
    """The single-axis passes `axis` runs, in order."""
    if axis == AXIS_BOTH:
        return (AXIS_HORIZONTAL, AXIS_VERTICAL)
    return (axis,)


def _rolled(read, rect, axis: str, shift: int, size) -> np.ndarray:
    """A pass's rolled copy over `rect`: `read` at `rect` moved back by
    `shift` along `axis`, wrapping at the canvas, so one run or two.

    Rolling the window `read(rect)` gives the same answer over the whole
    canvas and a wrong one over any other rect, which wraps at its own edge.
    """
    horizontal = axis == AXIS_HORIZONTAL
    length = size.w if horizontal else size.h
    count = rect.w if horizontal else rect.h
    start = ((rect.x if horizontal else rect.y) - shift) % length

    def run(at: int, n: int) -> np.ndarray:
        if horizontal:
            return read(Rect(at, rect.y, n, rect.h))
        return read(Rect(rect.x, at, rect.w, n))

    first = min(count, length - start)
    if first == count:
        return run(start, count)
    return np.concatenate((run(start, first), run(0, count - first)), axis=1 if horizontal else 0)


def _ramp(length: int, band: int, start: int, count: int) -> np.ndarray:
    """The weight along one axis over `count` positions from `start`: 1 at
    either border, 0 at `band` pixels inward."""
    at = np.arange(start, start + count)
    return np.clip((band - np.minimum(at, length - 1 - at)) / band, 0.0, 1.0)


def _weight_window(size, band: int, axis: str, rect) -> np.ndarray:
    """One pass's `(h, w)` weight over `rect`, from absolute coordinates."""
    if axis == AXIS_HORIZONTAL:
        return np.repeat(_ramp(size.w, band, rect.x, rect.w)[None, :], rect.h, axis=0)
    return np.repeat(_ramp(size.h, band, rect.y, rect.h)[:, None], rect.w, axis=1)


def _strip(size, band: int, axis: str, far: bool) -> Rect:
    """One edge's band, the whole length of the image."""
    if axis == AXIS_HORIZONTAL:
        return Rect(size.w - band if far else 0, 0, band, size.h)
    return Rect(0, size.h - band if far else 0, size.w, band)


def allowed_shifts(length: int, band: int) -> np.ndarray:
    """Every roll that keeps the rolled copy's own seam out of the band.

    Rolled by `d`, the copy's seam sits between positions `d - 1` and `d`,
    and both have to be at depth `band` or more from their nearest edge.
    """
    return np.arange(band + 1, length - band)


def _fast_scores(read, size, scoring, *, band: int, axis: str) -> np.ndarray:
    """For every roll `d` in `0..length - 1` at once, the band-weighted
    squared difference between `read` and its copy rolled by `d`, float64.

    `sum w(x) (s(x) - s(x - d))^2` is `sum w s^2`, plus `w` correlated with
    `s^2`, minus twice `w s` correlated with `s`. The first two need only
    `s^2` summed across the lines, so each line costs one pair of FFTs.
    """
    horizontal = axis == AXIS_HORIZONTAL
    length, lines = (size.w, size.h) if horizontal else (size.h, size.w)
    at = np.arange(length)
    weights = np.maximum(band - np.minimum(at, length - 1 - at), 0).astype(np.float64)
    squares = np.zeros(length)
    cross = np.zeros(length // 2 + 1, dtype=np.complex128)
    chunk = max(1, _SEARCH_CELLS // (length * 4))
    for start in range(0, lines, chunk):
        check_cancelled()
        count = min(chunk, lines - start)
        if horizontal:
            values = scoring(read(Rect(0, start, length, count)))
        else:
            values = scoring(read(Rect(start, 0, count, length))).transpose(1, 0, 2)
        values = values.astype(np.float64)
        squares += (values * values).sum(axis=(0, 2))
        weighted = np.fft.rfft(values * weights[None, :, None], axis=1)
        weighted *= np.conj(np.fft.rfft(values, axis=1))
        cross += weighted.sum(axis=(0, 2))
    shifted = np.fft.irfft(np.fft.rfft(weights) * np.conj(np.fft.rfft(squares)), n=length)
    return (weights * squares).sum() + shifted - 2.0 * np.fft.irfft(cross, n=length)


def _exact_scores(read, size, scoring, *, band: int, axis: str, shifts) -> list[int]:
    """`_fast_scores` at each of `shifts`, in integers, over the two band
    strips. A squared byte difference fits int32; the sums do not."""
    totals = [0] * len(shifts)
    across = (0, 2) if axis == AXIS_HORIZONTAL else (1, 2)
    for far in (False, True):
        strip = _strip(size, band, axis, far)
        ours = scoring(read(strip)).astype(np.int32)
        ramp = np.arange(1, band + 1) if far else np.arange(band, 0, -1)
        for i, shift in enumerate(shifts):
            check_cancelled()
            apart = ours - scoring(_rolled(read, strip, axis, int(shift), size))
            np.multiply(apart, apart, out=apart)
            by_depth = apart.sum(axis=across, dtype=np.int64)
            totals[i] += int((by_depth * ramp).sum())
    return totals


def best_shift(read, size, scoring, *, band: int, axis: str) -> int:
    """The allowed roll along `axis` at which `read` agrees most with its
    rolled copy inside the band. Ties go to the roll nearest half, then to
    the smaller, so a flat image gets half."""
    length = size.w if axis == AXIS_HORIZONTAL else size.h
    shifts = allowed_shifts(length, band)
    away = np.abs(shifts - length // 2)
    shortlist = np.arange(shifts.size)
    if shifts.size > RESCORED:
        fast = np.rint(_fast_scores(read, size, scoring, band=band, axis=axis)[shifts])
        # Half always, so float error on a large image cannot rank it out.
        half = int(np.flatnonzero(away == 0)[0])
        shortlist = np.union1d(np.lexsort((shifts, away, fast))[:RESCORED], [half])
    exact = _exact_scores(read, size, scoring, band=band, axis=axis, shifts=shifts[shortlist])
    scored = [(exact[n], int(away[i]), int(shifts[i])) for n, i in enumerate(shortlist)]
    return min(scored)[2]


def _write_rect(document):
    """The write rect, clipped to the canvas and any selection's bounds.
    `ops/pixelate.py`'s shape: read the whole layer, narrow the write."""
    doc_rect = document.rect
    selection = document.selection
    return doc_rect if selection is None else selection.bounds.intersect(doc_rect)


def _picked(a: np.ndarray, b: np.ndarray, take: np.ndarray) -> np.ndarray:
    """`b` where `take`, `a` elsewhere. Never a third value, on either
    document kind."""
    if a.ndim == 3:
        return np.where(take[:, :, None], b, a)
    return np.where(take, b, a)


def _smoothed(a: np.ndarray, b: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """A premultiplied-RGBA lerp, rounded the way the rest of the program
    rounds a float back to a byte."""
    from daubed.ops.blur import premultiply, unpremultiply

    pa = premultiply(a).astype(np.float64)
    pb = premultiply(b).astype(np.float64)
    mixed = pa + (pb - pa) * weight[:, :, None]
    return unpremultiply(np.clip(np.rint(mixed), 0, 255).astype(np.uint8))


def _scoring_for(palette):
    """What Cut compares two sources on, as `(h, w, 4)` uint8: premultiplied
    RGBA, or an indexed window's palette colours. Never raw indices, which
    are labels."""
    if palette is None:
        from daubed.ops.blur import premultiply

        return premultiply
    return lambda indices: indexed_scoring(indices, palette)


class _Pass:
    """One single-axis pass as a `window(rect)` over `read`, itself a
    `window(rect)`: the layer for the first pass, the pass before for the
    next. Never clipped to the selection: a later pass reads this one at
    rows the selection does not cover."""

    def __init__(self, read, size, scoring, *, band: int, axis: str, blend: str, source: str):
        self._read = read
        self._size = size
        self._scoring = scoring
        self._band = band
        self._axis = axis
        self._blend = blend
        self._horizontal = axis == AXIS_HORIZONTAL
        self._length = size.w if self._horizontal else size.h
        #: None until the first window works a Best match out.
        self._shift = None if source == SOURCE_BEST else self._length // 2
        self._depths = None

    def _roll(self) -> int:
        if self._shift is None:
            self._shift = best_shift(
                self._read, self._size, self._scoring, band=self._band, axis=self._axis
            )
        return self._shift

    def window(self, rect: Rect) -> np.ndarray:
        a = self._read(rect)
        b = _rolled(self._read, rect, self._axis, self._roll(), self._size)
        if self._blend == BLEND_CUT:
            return _picked(a, b, self._cut_window(rect))
        if self._blend == BLEND_SMOOTH:
            return self._smooth_window(rect, a, b)
        weight = _weight_window(self._size, self._band, self._axis, rect)
        return _picked(a, b, stipple_mask(weight, rect.x, rect.y))

    def _smooth_window(self, rect: Rect, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """The lerp, over the band's part of `rect` only. A weight of 0 is
        not a no-op: the premultiplied round trip rounds a partly clear
        pixel and blanks the colour under a clear one, so run over the
        interior it rewrites pixels the band never reaches."""
        start, count = (rect.x, rect.w) if self._horizontal else (rect.y, rect.h)
        ramp = _ramp(self._length, self._band, start, count)
        inside = np.flatnonzero(ramp > 0)
        out = a.copy()
        # One run at each edge the rect reaches, so two at most.
        for run in np.split(inside, np.flatnonzero(np.diff(inside) > 1) + 1):
            if not run.size:
                continue
            part = slice(int(run[0]), int(run[-1]) + 1)
            if self._horizontal:
                out[:, part] = _smoothed(a[:, part], b[:, part], ramp[None, part])
            else:
                out[part] = _smoothed(a[part], b[part], ramp[part, None])
        return out

    def _cut_window(self, rect: Rect) -> np.ndarray:
        """Where over `rect` the cut takes the rolled copy: each edge's
        outer pixels, to the depth its cut reaches on that row or column."""
        if self._depths is None:
            self._depths = self._cut_depths()
        near, far = self._depths
        if self._horizontal:
            along, across = (rect.x, rect.w), slice(rect.y, rect.y + rect.h)
        else:
            along, across = (rect.y, rect.h), slice(rect.x, rect.x + rect.w)
        at = np.arange(along[0], along[0] + along[1])[None, :]
        take = (at < near[across, None]) | (self._length - 1 - at < far[across, None])
        return take if self._horizontal else take.T

    def _cut_depths(self) -> tuple[np.ndarray, np.ndarray]:
        """How many pixels in from the near and the far edge the rolled copy
        is taken, per position across the pass: `1..band` each."""
        depths = []
        for far in (False, True):
            check_cancelled()
            strip = _strip(self._size, self._band, self._axis, far)
            # Band-wide strips only: whole-image planes of these are gigabytes.
            ours = self._scoring(self._read(strip)).astype(np.int32)
            theirs = self._scoring(
                _rolled(self._read, strip, self._axis, self._roll(), self._size)
            ).astype(np.int32)
            ours -= theirs
            np.multiply(ours, ours, out=ours)
            cost = ours.sum(axis=2, dtype=np.int64)
            # To (position across the pass, depth from this edge).
            if not self._horizontal:
                cost = cost.T
            if far:
                cost = cost[:, ::-1]
            pinned = int(np.argmin(cost[0] + cost[-1]))
            depths.append(cheapest_path(cost, pinned) + 1)
        return depths[0], depths[1]


def seamless_render(document, *, band: int, axis: str, blend: str, source: str = DEFAULT_SOURCE):
    """A `render(rect)`: the active layer's final pixels over `rect`, after
    selection masking, `(h, w, 4)` on truecolour or `(h, w)` indices.

    `apply` commits this over the whole write rect and the preview asks it
    for whatever the canvas exposes, so the two share one computation. Every
    input is read by absolute position (the rolled copy, the weight, the
    dither phase, the cut, a Best match's roll), so any `rect` gives the
    matching crop of the whole. The selection masks once, over the last pass.
    """
    pixels = document.layers[document.active_index].pixels
    size = document.size
    write_rect = _write_rect(document)
    selection = document.selection

    def window(rect: Rect) -> np.ndarray:
        return pixels[rect.slices()]

    scoring = _scoring_for(document.palette)
    for one in _passes(axis):
        window = _Pass(
            window, size, scoring, band=band, axis=one, blend=blend, source=source
        ).window

    def render(rect: Rect) -> np.ndarray:
        final = pixels[rect.slices()].copy()
        region = rect.intersect(write_rect)
        if region.is_empty:
            return final
        candidate = masked_candidate(pixels[region.slices()], window(region), selection, region)
        final[Rect(region.x - rect.x, region.y - rect.y, region.w, region.h).slices()] = candidate
        return final

    return render


class SeamlessOperation(Operation):
    name = "seamless"
    title = "Make Seamless..."
    help_page = "09-changing-the-whole-image"
    menu = MENU_EFFECTS
    category = CATEGORY_TEXTURE
    icon = "effect-seamless"
    presets = True
    #: A preset saved before Take from existed applies what it did then.
    legacy_preset_defaults = {"source": SOURCE_CENTRE}
    status_tip = (
        "Bring the image's own content into its border so it tiles. The "
        "outer band is replaced by content from elsewhere in the image, which "
        "is what makes the edges match."
    )

    def options_schema(self) -> tuple:
        low, high = BAND_RANGE
        return (
            IntOption(
                name="band",
                label="Band",
                minimum=low,
                maximum=high,
                default=DEFAULT_BAND,
                suffix=" px",
                tip=(
                    "How deep from each edge the new content reaches. Those "
                    "pixels are replaced by content from elsewhere in the image."
                ),
                slider=True,
            ),
            ChoiceOption(
                name="blend",
                label="Blend",
                choices=BLEND_CHOICES,
                default=DEFAULT_BLEND,
                tip=(
                    "Cut swaps the two sources along the line where they "
                    "agree most, so shapes are neither ghosted nor "
                    "stippled. Dither fades between them in a dot pattern. "
                    "Neither invents a colour, unless a feathered "
                    "selection blends the edge. Smooth mixes them, "
                    "truecolour only."
                ),
            ),
            ChoiceOption(
                name="axis",
                label="Tile on",
                choices=AXIS_CHOICES,
                default=AXIS_BOTH,
                tip=(
                    "Which edges have to match. A wall texture that tiles "
                    "only sideways should not have its top and bottom "
                    "rewritten."
                ),
            ),
            ChoiceOption(
                name="source",
                label="Take from",
                choices=SOURCE_CHOICES,
                default=DEFAULT_SOURCE,
                tip=(
                    "Where the band's new content comes from. Centre takes "
                    "it from half the image away. Best match looks for the "
                    "distance at which the image agrees most with its own "
                    "border, which keeps a regular pattern (brick courses, "
                    "planks) in step across the seam."
                ),
            ),
        )

    def option_state(self, name: str, document=None) -> OptionState:
        """Smooth greyed on an indexed document, and the shown value moved
        off it, the shape Anti-alias gives its Outline only: a greyed entry
        alone would leave the combo reading Smooth while the run cut."""
        value = self.option(name)
        if name != "blend" or document is None or document.palette is None:
            return OptionState(True, value)
        shown = DEFAULT_BLEND if value == BLEND_SMOOTH else value
        return OptionState(
            True, shown, disabled_choices=((BLEND_SMOOTH, INDEXED_SMOOTH_UNAVAILABLE_REASON),)
        )

    def availability(self, document) -> Availability:
        if max_band(document.size) < 1:
            return Availability(False, TOO_SMALL_REASON)
        # A pixel edit a selection genuinely narrows, exactly like Pixelate:
        # the write is an existing value, not an invented colour, so this
        # must not call refuse_indexed_selection.
        return Availability(True)

    def _build(self, values, document):
        """The `render` both `apply` and the preview run, or None where the
        image is too small to have a band at all."""
        limit = max_band(document.size)
        if limit < 1:
            return None
        band = min(int(values.get("band", DEFAULT_BAND)), limit)
        axis = str(values.get("axis", AXIS_BOTH))
        blend = str(values.get("blend", DEFAULT_BLEND))
        # The dialog shows the default for a stored Smooth; a headless run
        # holding one (a macro step, a preset) has to get the same.
        if document.palette is not None and blend == BLEND_SMOOTH:
            blend = DEFAULT_BLEND
        source = str(values.get("source", DEFAULT_SOURCE))
        return seamless_render(document, band=band, axis=axis, blend=blend, source=source)

    def preview_window(self, values, document):
        return self._build(values, document)

    def tiled_preview_axes(self, values):
        axis = str(values.get("axis", AXIS_BOTH))
        return (axis != AXIS_VERTICAL, axis != AXIS_HORIZONTAL)

    def apply(self, document, values) -> bool:
        render = self._build(values, document)
        if render is None:
            return False
        write_rect = _write_rect(document)
        if write_rect.is_empty:
            return False
        index = document.active_index
        layer = document.layers[index]
        candidate = render(write_rect)
        if np.array_equal(candidate, layer.pixels[write_rect.slices()]):
            return False

        before = layer.clone_content()
        layer.pixels[write_rect.slices()] = candidate
        # touch() before record_snapshot, which itself does not touch: the
        # compositor's ordering rule (touch, then let the caller invalidate).
        layer.touch()
        commands.record_snapshot(document, before, index, description=DESCRIPTION)
        return True


__all__ = [
    "AXIS_BOTH",
    "AXIS_HORIZONTAL",
    "AXIS_VERTICAL",
    "BLEND_CUT",
    "BLEND_DITHER",
    "BLEND_SMOOTH",
    "DEFAULT_BLEND",
    "DEFAULT_SOURCE",
    "INDEXED_SMOOTH_UNAVAILABLE_REASON",
    "SOURCE_BEST",
    "SOURCE_CENTRE",
    "TOO_SMALL_REASON",
    "SeamlessOperation",
    "allowed_shifts",
    "best_shift",
    "max_band",
]
