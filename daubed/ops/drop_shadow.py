"""Drop Shadow: an offset, softened silhouette composited under the original.

The silhouette is computed the same way `ops/morphology.py`/`ops/outline.py`
compute the opaque mask (indexed: the palette's `opaque_lut`, so every
alpha-0 entry is transparent; truecolour: `alpha != 0`), then offset
by Distance at Angle and softened by Shadow Radius. **No dilate is involved**:
unlike Outline, nothing here grows the shape first, it is the same silhouette
just moved and blurred.

**Angle convention**: 0 degrees points along +x (right); the document's y
axis increases downward (`core/geometry.py`'s own convention), so
`dx = Distance * cos(angle)`, `dy = Distance * sin(angle)` sweeps from +x
toward +y as Angle grows, which reads as clockwise on screen. The default,
45 degrees, points down-right, the ordinary drop-shadow direction. Both
offsets round to the nearest whole pixel (half away from zero); sub-pixel
shadow placement is not offered.

**Softening is a plain single-channel blur, not `ops/blur.py`'s
premultiplied one.** A drop shadow's silhouette is a coverage field with one
channel, so there is no second channel for an invisible pixel's colour to
bleed into: the trap `ops/blur.py` exists to avoid does not exist here.
`gaussian_weights` is imported directly from `ops/blur.py` rather than
duplicated, the same way `ops/outline.py` imports `dilate_mask` from
`ops/morphology.py` rather than reimplementing it: it is a plain, Qt-free
function with no blur-specific state attached to it. The offset silhouette
(boolean) is scaled to 0/255 and run through `ops/kernel.py`'s own
`separable`, matching how `separable` is exercised elsewhere in this program
(a `(h, w, 1)` channel array, the shape `ops/kernel.py`'s own tests use), then
divided back down to a 0..1 float. This reuses the tested accumulation and
half-up rounding in one place rather than writing a second, float-native
convolution: the same small quantisation `ops/blur.py`'s own docstring notes
for reusing `separable` as-is applies here too, and is harmless for the same
reason, it never invents a value outside 0..1.

**On an indexed document**, where a pixel cannot hold partial alpha, the
shadow is a chosen **palette index**, and its strength renders as a Bayer
dither rather than as alpha, reusing `core/stamp.py`'s `stipple_mask`. That
function is document-anchored (`origin_x`/`origin_y` are the document
coordinates of the coverage array's `[0, 0]` cell), and this module passes
the position of whatever window the kernel was handed for exactly that
reason: an anchor at that window's own local `(0, 0)` instead would make the
dither pattern crawl as the shadow moves, the same defect `core/stamp.py`'s
own docstring warns a dab-anchored matrix would produce.

**The tiling half of that hazard is currently masked, and only by luck.** The
Bayer matrix is 8x8, so a tile whose origin is a multiple of 8 has the same
phase whether it is anchored at the document or at its own corner, and `TILE`
is 256. Measured: with the anchor deliberately moved to the tile's own `(0, 0)`
the render is bit-identical to the untiled one at `tile` 256 and 128, and
differs at 250 and 100. So the document anchor is load-bearing today for the
*selection* case, where `apply_kernel`'s window starts at the selection's own
bounds grown by the halo and lands on any coordinate at all, and it becomes
load-bearing for tiling the moment `TILE` stops being a multiple of 8. Do not
read the constant as protection: it is a coincidence, not a guarantee.

**This effect runs through `ops/kernel.py`'s seam**, so `apply_kernel` owns
the write geometry, the selection mask, the no-op check and the snapshot, and
`tiled` inside it splits the work across cores. That is what forces the
kernel to be a `PlacedKernel` rather than a plain one: both the dither anchor
above and the validity mask below are questions about *where* a window is,
which a sub-window cannot answer from its own contents. Where the dithered mask
is set and the pixel is not already opaque in the original, the shadow index
is written; opaque original pixels are never overwritten, so the shadow never
shows through or over existing content. Only Draw Shadow (below) is the
exception, since there the original is removed rather than kept on top.

**On a truecolour document**, the shadow is real RGBA, composited
*underneath* the original: `Opacity` and the colour option's own alpha
compound multiplicatively (`coverage * Opacity/100 * colour_alpha/255`), so a
translucent shadow colour is scaled down further by Opacity and Opacity 100
with a fully opaque colour gives a solid silhouette wherever coverage is 1.
**`core/stamp.py`'s `composite_over(before, colour, coverage)` does not fit
this direction and is not reused for it**: that function composites one flat
`colour` over a varying `before` array, which is the Brush's own shape (a
flat paint colour over the varying pixels beneath it). Here the *original*,
not the shadow, is the thing on top, and the original is exactly the varying
array `composite_over` expects to receive as the *background*, not the
foreground: the direction is reversed. So this module writes its own small
straight-over-straight Porter-Duff blend (`_straight_over`, top and bottom
both arrays) rather than force `composite_over`'s single-flat-colour shape
into a role it was not built for. Wherever the original is fully opaque, the
formula already reduces to "the original wins" with no special case needed.

**Only Draw Shadow** replaces the layer's visible content with the shadow
alone at its offset position: on an indexed document, every cell becomes
either the shadow index (where dithered) or the transparent index (nothing
else is on an indexed document, since "not opaque" already means "the
transparent index" there); if the document has no transparent index there is
nothing to clear content to, so the shadow is still drawn (over the artwork
too) and the original is left in place outside it, matching how
`ops/morphology.py`'s erode already treats the same absence. On a truecolour
document the result is exactly the shadow's own RGBA, nothing from the original layer at all.

**The shadow clips to the canvas; it never grows it.** The read window
reaches past the write region (by Shadow Radius on every side, plus the
offset itself, since the silhouette pixels the write region needs live at
`write_rect - offset`), but the write itself stays clipped to
`document.rect` intersected with any selection, exactly like every other
kernel operation's write geometry, and the layer's own pixel array is never resized.
Growing the canvas first, if a shadow needs more room, is `Image > Canvas
Size`, a separate deliberate step this module does not perform itself.

**Runs in index space and does not refuse under a selection**, the same
reasoning as Morphology and Outline: this writes an existing index or alpha
value rather than inventing a colour between palette entries, so a selection
narrows it exactly as it narrows a brush stroke.

**The colour is two declared options, not one**, the same pattern as
Outline's own colour pair: `shadow_index` (a palette index) is live on an
indexed document, `shadow_colour` (an RGBA value) is live on a truecolour
one, and `option_state` greys whichever does not apply while still reporting
the value actually stored.
"""

from __future__ import annotations

import math

import numpy as np

from daubed.core.geometry import Rect
from daubed.core.options import BoolOption, ColourOption, IndexOption, IntOption, OptionState
from daubed.core.stamp import stipple_mask
from daubed.ops.base import CATEGORY_EDGES, MENU_EFFECTS, Availability, Operation
from daubed.ops.blur import gaussian_weights
from daubed.ops.kernel import (
    EdgeBehaviour,
    PlacedKernel,
    apply_kernel,
    kernel_preview,
    read_window,
    separable,
    tiled,
)

DEFAULT_DISTANCE = 4
DISTANCE_RANGE = (0, 100)

DEFAULT_ANGLE = 45
ANGLE_RANGE = (0, 359)

DEFAULT_SHADOW_RADIUS = 3
SHADOW_RADIUS_RANGE = (0, 50)

DEFAULT_OPACITY = 75
OPACITY_RANGE = (0, 100)

DEFAULT_ONLY_DRAW_SHADOW = False

DEFAULT_INDEX = 0
DEFAULT_COLOUR = (0, 0, 0, 255)

#: Tile edge for the seam. 256 is what Blur measured best at, and this effect
#: has the same shape of per-tile work (a separable pass over a float
#: intermediate), unlike Morphology's dilate fill with its own early-out.
TILE = 256

#: Why the "wrong" half of the colour pair is greyed. Short, for a hovering
#: tooltip, the same shape `ops/outline.py`'s own reasons use.
INDEX_OPTION_UNAVAILABLE_REASON = (
    "This document is truecolour: the shadow uses the RGBA colour option instead."
)
COLOUR_OPTION_UNAVAILABLE_REASON = (
    "This document is indexed: the shadow uses the palette-index option instead."
)


def _round_half_away_from_zero(value: float) -> int:
    if value >= 0:
        return int(math.floor(value + 0.5))
    return -int(math.floor(-value + 0.5))


def _offset(distance: int, angle_degrees: int) -> tuple[int, int]:
    """The (dx, dy) pixel offset for `distance` at `angle_degrees`. See the
    module docstring for the angle convention."""
    radians = math.radians(angle_degrees)
    dx = distance * math.cos(radians)
    dy = distance * math.sin(radians)
    return _round_half_away_from_zero(dx), _round_half_away_from_zero(dy)


def _validity(read_rect: Rect, size) -> np.ndarray:
    """Which cells of a `read_rect`-shaped window actually lie inside a
    `size`-shaped canvas, filtering out `CLAMP`'s repeated edge pixel the
    same way `ops/morphology.py`'s own `_validity` does; duplicated rather
    than imported since it is private there."""
    rows = np.arange(read_rect.y, read_rect.y + read_rect.h)
    cols = np.arange(read_rect.x, read_rect.x + read_rect.w)
    row_ok = (rows >= 0) & (rows < size.h)
    col_ok = (cols >= 0) & (cols < size.w)
    return row_ok[:, None] & col_ok[None, :]


def _blurred_coverage(opaque_source: np.ndarray, *, shadow_radius: int, inset: Rect) -> np.ndarray:
    """A boolean offset silhouette to a 0..1 float coverage array, blurred by
    `shadow_radius` and cropped to `inset` (discarding the CLAMP-affected
    margin the blur's own reach needed, the same crop-after-run shape
    `ops/kernel.py`'s `tiled` uses for its own halo).

    Runs through `ops/kernel.py`'s `separable` on a `(h, w, 1)` uint8 channel
    scaled to 0/255, not a native float pass. See the module docstring for
    why that reuse is the right call here.
    """
    weights = gaussian_weights(shadow_radius)
    coverage_u8 = (opaque_source.astype(np.uint8) * 255)[:, :, None]
    blurred_u8 = separable(weights)(coverage_u8)[:, :, 0]
    coverage_full = blurred_u8.astype(np.float64) / 255.0
    return coverage_full[inset.slices()]



def _shadow_source(
    pixels_channel: np.ndarray, window_rect: Rect, dx: int, dy: int, shadow_radius: int, size
):
    """The `(window, valid)` pair shared by both document-kind paths: the raw
    read and its in-bounds mask, at `window_rect` shifted back by the offset
    and grown by `shadow_radius` for the blur's own reach.

    `window_rect` is where the caller's own window sits in *document*
    coordinates, and both results come back shaped like
    `window_rect.expanded(shadow_radius)`, which is also the shape `inset`
    (built by each caller) crops back down to `window_rect` itself.

    **Two rects, not one, and they are only the same rect when the array
    handed in is the whole document.** The read is addressed in the array's
    own coordinates, because that is what `read_window` indexes; the validity
    mask is asked in document coordinates, because "is this cell on the
    canvas" is a question about the canvas. A sub-window makes the two differ
    by the window's own origin, and using either one for both jobs is a
    silent error: the read lands in the wrong place, or the canvas gets
    clipped an origin away from where it is.

    Both are the *translated* rect rather than `window_rect` itself. The cells
    being asked about are the silhouette's, which live an offset away, so
    validating the un-translated rect would clip the canvas in the wrong place
    by exactly `(dx, dy)`.
    """
    source_rect = window_rect.expanded(shadow_radius).translated(-dx, -dy)
    local_rect = source_rect.translated(-window_rect.x, -window_rect.y)
    window = read_window(pixels_channel, local_rect, EdgeBehaviour.CLAMP)
    valid = _validity(source_rect, size)
    return window, valid


def _straight_over(
    top_rgb01: np.ndarray, top_a: np.ndarray, bottom_rgb01: np.ndarray, bottom_a: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Straight-alpha Porter-Duff "top over bottom", both sides full `(h, w
    [,3])` arrays rather than one flat colour. See the module docstring for
    why `core/stamp.py`'s `composite_over` (flat colour over a varying array)
    does not fit compositing a varying original over a flat-coloured shadow.

    Matches `composite_over`'s own formula and float-domain shape (0..1 in,
    0..1 out, `[:, :, None]` broadcasts for the alpha terms), just with the
    top side generalised from a scalar colour to an array.
    """
    inv = 1.0 - top_a
    out_a = top_a + bottom_a * inv
    safe_a = np.where(out_a > 0.0, out_a, 1.0)
    numerator = top_rgb01 * top_a[:, :, None] + bottom_rgb01 * (bottom_a * inv)[:, :, None]
    out_rgb01 = numerator / safe_a[:, :, None]
    out_rgb01 = np.where(out_a[:, :, None] > 0.0, out_rgb01, 0.0)
    return out_rgb01, out_a


def _indexed_kernel(
    document_size,
    *,
    dx: int,
    dy: int,
    shadow_radius: int,
    opacity_fraction: float,
    transparent_index,
    opaque_lut,
    index: int,
    palette_length: int,
    only_draw_shadow: bool,
) -> PlacedKernel:
    """The indexed shadow over whatever window it is handed.

    Placed rather than plain for two separate reasons, either of which alone
    would need it. The validity mask answers "is this silhouette cell inside
    the canvas" from absolute coordinates, and `stipple_mask`'s Bayer phase is
    a property of where a pixel *is*: a tile that anchored the dither at its
    own corner would put a visible seam on every tile boundary while looking
    correct in isolation.
    """

    def _kernel(window: np.ndarray, rect: Rect) -> np.ndarray:
        source, valid = _shadow_source(window, rect, dx, dy, shadow_radius, document_size)
        source = source[:, :, 0]
        opaque_source = valid & opaque_lut[source]

        inset = Rect(shadow_radius, shadow_radius, rect.w, rect.h)
        coverage = _blurred_coverage(opaque_source, shadow_radius=shadow_radius, inset=inset)
        # `rect` is the window's own document position, so it is the document
        # coordinate of `coverage[0, 0]`: exactly what the dither anchors to.
        stippled = stipple_mask(coverage * opacity_fraction, rect.x, rect.y)

        original = window[:, :, 0]
        original_opaque = opaque_lut[original]

        fill_index = max(0, min(palette_length - 1, int(index)))
        candidate = original.copy()
        if only_draw_shadow:
            # The original is removed, so the shadow under the artwork shows too.
            if transparent_index is not None:
                candidate[original_opaque] = transparent_index
            candidate[stippled] = fill_index
        else:
            candidate[stippled & ~original_opaque] = fill_index
        return candidate[:, :, None]

    return _kernel


def _truecolour_kernel(
    document_size,
    *,
    dx: int,
    dy: int,
    shadow_radius: int,
    opacity_fraction: float,
    colour,
    only_draw_shadow: bool,
) -> PlacedKernel:
    """The truecolour shadow over whatever window it is handed. Placed for the
    validity mask alone: real alpha needs no dither."""
    shadow_rgb01 = np.asarray(colour[:3], dtype=np.float64) / 255.0
    shadow_colour_alpha = colour[3] / 255.0

    def _kernel(window: np.ndarray, rect: Rect) -> np.ndarray:
        source, valid = _shadow_source(window, rect, dx, dy, shadow_radius, document_size)
        opaque_source = valid & (source[:, :, 3] != 0)

        inset = Rect(shadow_radius, shadow_radius, rect.w, rect.h)
        coverage = _blurred_coverage(opaque_source, shadow_radius=shadow_radius, inset=inset)
        shadow_a = coverage * opacity_fraction * shadow_colour_alpha  # (h, w)

        bottom_rgb01 = np.broadcast_to(shadow_rgb01, window.shape[:2] + (3,))
        if only_draw_shadow:
            out_rgb01 = bottom_rgb01
            out_a = shadow_a
        else:
            top_rgb01 = window[:, :, :3].astype(np.float64) / 255.0
            top_a = window[:, :, 3].astype(np.float64) / 255.0
            out_rgb01, out_a = _straight_over(top_rgb01, top_a, bottom_rgb01, shadow_a)

        candidate = np.empty_like(window)
        candidate[:, :, :3] = np.rint(np.clip(out_rgb01, 0.0, 1.0) * 255.0).astype(np.uint8)
        candidate[:, :, 3] = np.rint(np.clip(out_a, 0.0, 1.0) * 255.0).astype(np.uint8)
        return candidate

    return _kernel


def _radius(shadow_radius: int, dx: int, dy: int) -> int:
    """The seam's conservative scalar halo for a shadow at `(dx, dy)`.

    Exactly tight, with no slack. The worst kept cell sits at exactly this far
    from the window edge; its blurred coverage reads coverage cells out to
    `shadow_radius`, each of which reads the window a further `dx`/`dy` back,
    so the innermost kept cell's read lands on window index 0 precisely.
    Anything that shaves it (a per-axis refinement, a `//` where a `+`
    belongs) starts reading clamp-repeated values into kept pixels, which
    renders as a faint tile seam rather than as an error.
    """
    return shadow_radius + max(abs(dx), abs(dy))


def _seam(kernel: PlacedKernel, *, dx: int, dy: int, shadow_radius: int):
    """Tile the kernel and hand back `(kernel, radius, edge)`, so
    `apply_kernel` or `kernel_preview` owns the write geometry and the
    selection mask, and `apply_kernel` the no-op check and the snapshot.

    Two wraps rather than one: `apply_kernel` alone reads the whole document
    as a single window and runs the kernel over it in one pass, which is
    correct but single-threaded, and `tiled` inside it is what splits that
    window across cores. Blur and Morphology both use the same pair.
    """
    radius = _radius(shadow_radius, dx, dy)
    return (
        tiled(kernel, radius=radius, edge=EdgeBehaviour.CLAMP, tile=TILE),
        radius,
        EdgeBehaviour.CLAMP,
    )


def _indexed_seam(
    document,
    *,
    dx: int,
    dy: int,
    shadow_radius: int,
    opacity_fraction: float,
    index: int,
    only_draw_shadow: bool,
):
    palette = document.palette
    return _seam(
        _indexed_kernel(
            document.size,
            dx=dx,
            dy=dy,
            shadow_radius=shadow_radius,
            opacity_fraction=opacity_fraction,
            transparent_index=palette.transparent_index,
            opaque_lut=palette.opaque_lut,
            index=index,
            palette_length=len(palette),
            only_draw_shadow=only_draw_shadow,
        ),
        dx=dx,
        dy=dy,
        shadow_radius=shadow_radius,
    )


def _truecolour_seam(
    document,
    *,
    dx: int,
    dy: int,
    shadow_radius: int,
    opacity_fraction: float,
    colour,
    only_draw_shadow: bool,
):
    return _seam(
        _truecolour_kernel(
            document.size,
            dx=dx,
            dy=dy,
            shadow_radius=shadow_radius,
            opacity_fraction=opacity_fraction,
            colour=colour,
            only_draw_shadow=only_draw_shadow,
        ),
        dx=dx,
        dy=dy,
        shadow_radius=shadow_radius,
    )


class DropShadowOperation(Operation):
    name = "drop_shadow"
    title = "Drop Shadow..."
    help_page = "09-changing-the-whole-image"
    menu = MENU_EFFECTS
    category = CATEGORY_EDGES
    icon = "effect-drop-shadow"
    presets = True
    status_tip = (
        "Cast a soft shadow behind the opaque region, offset by distance and "
        "angle. Indexed: a dithered palette index; truecolour: real RGBA alpha."
    )

    def options_schema(self):
        distance_min, distance_max = DISTANCE_RANGE
        angle_min, angle_max = ANGLE_RANGE
        radius_min, radius_max = SHADOW_RADIUS_RANGE
        opacity_min, opacity_max = OPACITY_RANGE
        return (
            IntOption(
                name="distance",
                label="Distance",
                minimum=distance_min,
                maximum=distance_max,
                default=DEFAULT_DISTANCE,
                suffix=" px",
                tip="How far the shadow is offset from the original.",
                slider=True,
            ),
            IntOption(
                name="angle",
                label="Angle",
                minimum=angle_min,
                maximum=angle_max,
                default=DEFAULT_ANGLE,
                suffix=" deg",
                tip="0 points right; increasing sweeps clockwise on screen.",
                slider=True,
            ),
            IntOption(
                name="shadow_radius",
                label="Shadow Radius",
                minimum=radius_min,
                maximum=radius_max,
                default=DEFAULT_SHADOW_RADIUS,
                suffix=" px",
                tip="How much the offset silhouette is softened. 0 is crisp.",
                slider=True,
            ),
            IntOption(
                name="opacity",
                label="Opacity",
                minimum=opacity_min,
                maximum=opacity_max,
                default=DEFAULT_OPACITY,
                suffix=" %",
                tip="How strong the shadow is.",
                slider=True,
            ),
            BoolOption(
                name="only_draw_shadow",
                label="Only Draw Shadow",
                default=DEFAULT_ONLY_DRAW_SHADOW,
                tip="Replace the layer with the shadow alone, removing the original.",
            ),
            IndexOption(
                name="shadow_index",
                label="Shadow index",
                minimum=0,
                maximum=255,
                default=DEFAULT_INDEX,
                tip="The palette index the shadow is dithered with, on an indexed document.",
            ),
            ColourOption(
                name="shadow_colour",
                label="Shadow colour",
                default=DEFAULT_COLOUR,
                tip="The RGBA colour the shadow is composited with, on a truecolour document.",
            ),
        )

    def option_state(self, name: str, document=None) -> OptionState:
        """Grey whichever half of the colour pair does not apply to
        `document`. Mirrors `ops/outline.py`'s own override exactly."""
        if name == "shadow_index" and document is not None and document.palette is None:
            return OptionState(False, self.option(name), reason=INDEX_OPTION_UNAVAILABLE_REASON)
        if name == "shadow_colour" and document is not None and document.palette is not None:
            return OptionState(False, self.option(name), reason=COLOUR_OPTION_UNAVAILABLE_REASON)
        return super().option_state(name, document)

    def availability(self, document) -> Availability:
        # A pixel edit a selection genuinely narrows, exactly like Morphology
        # and Outline: this must not call refuse_indexed_selection.
        return Availability(True)

    def _kernel(self, values, document):
        """`(kernel, radius, edge)` for the seam: the one builder both `apply`
        and the preview run."""
        distance = int(values.get("distance", DEFAULT_DISTANCE))
        angle = int(values.get("angle", DEFAULT_ANGLE))
        shadow_radius = int(values.get("shadow_radius", DEFAULT_SHADOW_RADIUS))
        opacity = int(values.get("opacity", DEFAULT_OPACITY))
        only_draw_shadow = bool(values.get("only_draw_shadow", DEFAULT_ONLY_DRAW_SHADOW))
        opacity_fraction = opacity / 100.0
        dx, dy = _offset(distance, angle)

        if document.palette is not None:
            index = int(values.get("shadow_index", DEFAULT_INDEX))
            return _indexed_seam(
                document,
                dx=dx,
                dy=dy,
                shadow_radius=shadow_radius,
                opacity_fraction=opacity_fraction,
                index=index,
                only_draw_shadow=only_draw_shadow,
            )
        colour = values.get("shadow_colour", DEFAULT_COLOUR)
        return _truecolour_seam(
            document,
            dx=dx,
            dy=dy,
            shadow_radius=shadow_radius,
            opacity_fraction=opacity_fraction,
            colour=colour,
            only_draw_shadow=only_draw_shadow,
        )

    def preview_window(self, values, document):
        kernel, radius, edge = self._kernel(values, document)
        return kernel_preview(document, kernel, radius=radius, edge=edge)

    def apply(self, document, values) -> bool:
        kernel, radius, edge = self._kernel(values, document)
        return apply_kernel(document, kernel, radius=radius, edge=edge, description="Drop Shadow")


__all__ = ["DropShadowOperation"]
