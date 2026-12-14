"""Anti-alias: soften stair-stepped edges that are already in the image.

Two methods. **Stair-steps** is Scale3x edge extrapolation followed by a 3x3
box average, which is what makes this usable on pixel art rather than merely
a selective blur. The deciding property: a flat region, an isolated pixel and
a horizontal or vertical one-pixel line all come back **byte-identical**,
because Scale3x leaves every one of its nine selectors equal to the centre
pixel there. Only a stair-step corner gains an in-between colour.

Its reach is the 3x3 neighbourhood, so it softens 1:1 and 2:1 steps and
leaves the long runs of a 4:1 or 6:1 diagonal alone. **Along edges**
(`core/edge_smooth.py`) reaches further: each edge pixel is averaged along
its own edge's direction, out to Reach pixels, with a guard for one-pixel
features. The same shapes stay byte-identical under it, and so do 45-degree
lines whose ends lie inside the image (one running off the edge moves, since
the edge clamp turns its neighbours' tangents); the seam's halo is Reach
rather than 1.

Not to be confused with the *drawing* anti-alias a tool offers, and not an
upscaler. The Scale3x rule table is used as an intermediate and averaged
straight back to the original size, so the document's dimensions never change
and no larger image is produced.

**On an indexed document it picks the nearest existing shade**, the way a
pixel artist anti-aliases by hand, and never invents a colour: every index
written is already in the palette. The palette colours are looked up,
premultiplied and smoothed exactly as on truecolour, up to the blended float
target. That target is then unpremultiplied before anything compares against
it (at the outline an opaque pixel averaged with transparent ones would
otherwise read as a darkened copy of itself and pick a darker shade, a dark
rim around every sprite) and rounded once. A pixel takes the nearest entry to
that target only when the method moved it at all and that entry's RGB is
strictly closer to the target than its own entry's, so a flat area, a pixel
the method left alone and a duplicate colour at another index all keep their
indices.

**Every pixel keeps its own transparency there.** Candidates for a pixel are
only the entries whose alpha equals its own entry's, one nearest search per
distinct alpha, and a pixel whose own entry is fully transparent is never
searched at all. A palette with per-entry partial alpha (tRNS) would
otherwise let an opaque pixel land on a half-transparent entry by colour
proximity alone. The consequence is that Outline only can change nothing on
an indexed image, since its only effect is partial alpha at the outline, so
that choice is greyed there and a stored Outline only runs as All edges.

**The 3x block is never materialised.** The downsample of a Scale3x block is
`mean(E0..E8)`, and each `Ei` is already resolved to a real pixel, so the
whole effect is nine arrays summed and divided by nine. Expanding a 5000x5000
RGBA document threefold would be about 900 MB of intermediate for the same
answer, and tiling would only hide that allocation rather than remove it.

**Averaging, blending and the equality comparisons all happen in
premultiplied RGBA**, reusing `ops/blur.py`'s pair. A truecolour layer stores
*straight* alpha, so a fully transparent pixel can carry arbitrary real RGB,
and averaging straight RGB would let an invisible pixel's colour bleed into a
visible neighbour the moment the window spans both. Premultiplying is also
what canonicalises every fully-transparent pixel to `(0, 0, 0, 0)` before the
Scale3x equality tests run: without that, a sprite sitting on a transparent
border whose invisible RGB varies reads as a field of edges and gets softened
where nothing is visible at all. The known, accepted consequence is that at
alpha 1, straight RGB 200 and 201 both premultiply to 1 and therefore compare
equal, a distinction no display can show.

There is exactly one rounding step in the whole pipeline: the blend toward
the original happens in premultiplied space *before* it, so Strength 100 is
bit-identical to the unblended average.

**Tolerance** loosens the equality tests the same way the wand's and Fill's
Tolerance do: `core.colour_match.tolerance_to_limit` turns the percentage into
a per-channel limit in steps, and two premultiplied pixels are the same when
no channel differs by more than that. At 0 the tests are exact, so nearly flat
art (a JPEG import, a lightly noised fill) otherwise never fires a rule.

**Edges** chooses what counts as an edge by choosing what the tests compare,
never by running a second pass. Outline only compares alpha alone, so a
colour edge between two equally opaque pixels is invisible to it. Inside only
compares everything as All edges does, then keeps the result only where the
pixel's whole neighbourhood has one alpha, so the silhouette band is left
exactly as it was. The neighbourhood is whatever the method reads: 3x3 for
Stair-steps, the square out to Reach for Along edges, since a pixel four in
from the outline still averages transparent pixels along its edge at Reach 4.
Averaging stays premultiplied in every scope.

Edge behaviour is `CLAMP` unless **Wrap around edges** is on, which reads past
one canvas edge from the opposite one, for a tiling texture or flat. The
choice goes to the tiled seam, whose halo is the only place the kernel's
reach crosses the canvas edge; the kernel's own clamp only ever meets the halo
band the seam crops away.
"""

from __future__ import annotations

import numpy as np

from daubed.core.colour_match import tolerance_to_limit
from daubed.core.edge_smooth import edge_smooth_average
from daubed.core.options import BoolOption, ChoiceOption, IntOption, OptionState
from daubed.core.scale3x import scale3x_selectors, shift
from daubed.ops.base import CATEGORY_BLUR_SHARPEN, MENU_EFFECTS, Operation
from daubed.ops.blur import premultiply, unpremultiply
from daubed.ops.kernel import (
    EdgeBehaviour,
    Kernel,
    apply_kernel,
    kernel_preview,
    tiled,
    unplaced,
)

METHOD_STAIR_STEPS = "scale3x"
METHOD_ALONG_EDGES = "along_edges"
METHOD_CHOICES = (
    (METHOD_STAIR_STEPS, "Stair-steps"),
    (METHOD_ALONG_EDGES, "Along edges"),
)
DEFAULT_METHOD = METHOD_STAIR_STEPS

DEFAULT_STRENGTH = 100
STRENGTH_RANGE = (0, 100)

DEFAULT_REACH = 2
REACH_RANGE = (1, 4)

DEFAULT_TOLERANCE = 0
TOLERANCE_RANGE = (0, 100)

EDGES_ALL = "all"
EDGES_OUTLINE = "outline"
EDGES_INSIDE = "inside"
EDGES_CHOICES = (
    (EDGES_ALL, "All edges"),
    (EDGES_OUTLINE, "Outline only"),
    (EDGES_INSIDE, "Inside only"),
)
DEFAULT_EDGES = EDGES_ALL

DEFAULT_WRAP = False

#: Stair-steps reaches exactly one pixel: Scale3x reads a 3x3 neighbourhood
#: and nothing wider. Along edges reaches its Reach.
RADIUS = 1

#: What the tile wrap runs at, matching Blur's. Measured at Strength 100 on a
#: four-level truecolour canvas: 0.04 s at 512x512, 0.24 s at 2048x2048 and
#: 1.95 s at 5000x5000, so a fixed reach-1 pass lands below the radius-8
#: Gaussian it is compared against. Against Stair-steps on the same machine at
#: 5000x5000: Along edges at Reach 2 costs 1.13x, Reach 4 1.22x, and an
#: indexed image 1.20x.
TILE = 256

OUTLINE_ON_INDEXED_REASON = (
    "On an indexed image Anti-alias keeps every pixel's transparency, so "
    "Outline only would change nothing."
)


def uniform_alpha(alpha: np.ndarray, reach: int) -> np.ndarray:
    """`(h, w)`: whether every pixel within `reach` (a square, clamped at the
    array's edges) has the same alpha as every other. `alpha` is `(h, w, 1)`.

    The running maximum and minimum over the square, one axis at a time, agree
    exactly where the square holds a single value.
    """
    high = low = alpha
    for axis_shift in ((1, 0), (0, 1)):
        next_high, next_low = high, low
        for step in range(1, reach + 1):
            for sign in (1, -1):
                dx, dy = axis_shift[0] * step * sign, axis_shift[1] * step * sign
                next_high = np.maximum(next_high, shift(high, dx, dy))
                next_low = np.minimum(next_low, shift(low, dx, dy))
        high, low = next_high, next_low
    return (high == low)[:, :, 0]


def _stair_steps_average(source: np.ndarray, key: np.ndarray | None, limit: int) -> np.ndarray:
    """The mean of the nine Scale3x selectors, as float64."""
    total = np.zeros(source.shape, dtype=np.float64)
    for selector in scale3x_selectors(source, key=key, limit=limit):
        total += selector
    return total / 9.0


def method_reach(method: str, reach: int) -> int:
    """How far the method reads from a pixel: 1 for Stair-steps, `reach`
    for Along edges. The seam's halo, and the Inside only neighbourhood."""
    return reach if method == METHOD_ALONG_EDGES else RADIUS


def blended_target(
    source: np.ndarray,
    strength: int,
    *,
    method: str = DEFAULT_METHOD,
    tolerance: int = DEFAULT_TOLERANCE,
    reach: int = DEFAULT_REACH,
    edges: str = DEFAULT_EDGES,
) -> np.ndarray:
    """The smoothed result for premultiplied RGBA `source`, blended toward it
    by `strength / 100`, as unrounded float64.

    Everything the effect computes before its single rounding step, which is
    the caller's: the truecolour kernel rounds and unpremultiplies.
    """
    limit = tolerance_to_limit(tolerance)
    key = source[:, :, 3:] if edges == EDGES_OUTLINE else None
    if method == METHOD_ALONG_EDGES:
        average = edge_smooth_average(source, key=key, limit=limit, reach=reach)
    else:
        average = _stair_steps_average(source, key, limit)

    original = source.astype(np.float64)
    blended = original + (average - original) * (strength / 100.0)
    if edges == EDGES_INSIDE:
        keep = uniform_alpha(source[:, :, 3:], method_reach(method, reach))
        blended = np.where(keep[:, :, None], blended, original)
    return blended


def antialias_kernel(
    strength: int,
    *,
    method: str = DEFAULT_METHOD,
    tolerance: int = DEFAULT_TOLERANCE,
    reach: int = DEFAULT_REACH,
    edges: str = DEFAULT_EDGES,
) -> Kernel:
    """The whole effect as a position-blind `Kernel`.

    Premultiply, smooth by `method` (the nine Scale3x selectors averaged, or
    the average along each edge), blend toward the original by
    `strength / 100` **in premultiplied space and before the single rounding
    step**, then unpremultiply. See the module docstring for why every one of
    those steps is premultiplied.
    """

    def _kernel(window: np.ndarray) -> np.ndarray:
        source = premultiply(window)
        blended = blended_target(
            source, strength, method=method, tolerance=tolerance, reach=reach, edges=edges
        )
        rounded = np.clip(np.floor(blended + 0.5), 0.0, 255.0).astype(np.uint8)
        return unpremultiply(rounded)

    return _kernel


def indexed_antialias_kernel(
    palette,
    strength: int,
    *,
    method: str = DEFAULT_METHOD,
    tolerance: int = DEFAULT_TOLERANCE,
    reach: int = DEFAULT_REACH,
    edges: str = DEFAULT_EDGES,
) -> Kernel:
    """The effect on an `(h, w, 1)` window of palette indices, picking the
    nearest existing shade. See the module docstring for each step's reason.
    """
    # Padded to 256 so an index past the palette's end reads as transparent
    # rather than raising, and is therefore left alone.
    entries = np.zeros((256, 4), dtype=np.uint8)
    entries[: len(palette)] = palette.entries
    alphas = palette.entries[:, 3]
    exclude_for = {
        int(alpha): np.flatnonzero(alphas != alpha).tolist() for alpha in np.unique(alphas)
    }

    def _kernel(window: np.ndarray) -> np.ndarray:
        indices = window[:, :, 0]
        source = premultiply(entries[indices])
        blended = blended_target(
            source, strength, method=method, tolerance=tolerance, reach=reach, edges=edges
        )
        alpha = blended[:, :, 3]
        scale = np.where(alpha > 0, alpha, 255.0) / 255.0
        target = np.clip(np.floor(blended[:, :, :3] / scale[:, :, None] + 0.5), 0, 255)
        target = target.astype(np.int64)
        own_rgb = entries[indices, :3].astype(np.int64)
        own_alpha = entries[indices, 3]

        moved = (blended != source).any(axis=2)
        qualifies = (own_alpha > 0) & moved & (target != own_rgb).any(axis=2)
        result = indices.copy()
        # Each group is never empty: its own pixels' entry has that alpha.
        for group_alpha in np.unique(own_alpha[qualifies]):
            group = qualifies & (own_alpha == group_alpha)
            wanted = target[group]
            picked = palette.nearest_indices(wanted, exclude=exclude_for[int(group_alpha)])
            picked_distance = ((entries[picked, :3].astype(np.int64) - wanted) ** 2).sum(axis=1)
            own_distance = ((own_rgb[group] - wanted) ** 2).sum(axis=1)
            current = result[group]
            closer = picked_distance < own_distance
            current[closer] = picked[closer]
            result[group] = current
        return result[:, :, None]

    return _kernel


class AntialiasOperation(Operation):
    name = "antialias"
    title = "Anti-alias..."
    help_page = "02-tools"
    menu = MENU_EFFECTS
    category = CATEGORY_BLUR_SHARPEN
    icon = "effect-antialias"
    presets = True
    status_tip = (
        "Smooth stair-stepped edges already in the image, leaving flat areas, "
        "isolated pixels and horizontal or vertical single-pixel lines "
        "untouched. On an indexed image "
        "it picks the nearest palette shade."
    )

    def options_schema(self):
        minimum, maximum = STRENGTH_RANGE
        return (
            ChoiceOption(
                name="method",
                label="Method",
                choices=METHOD_CHOICES,
                default=DEFAULT_METHOD,
                tip=(
                    "Stair-steps softens the corners of short steps (1:1 and 2:1 "
                    "diagonals). Along edges averages along each edge, so it also "
                    "smooths the long shallow steps of a 4:1 or 6:1 diagonal."
                ),
            ),
            IntOption(
                name="strength",
                label="Strength",
                minimum=minimum,
                maximum=maximum,
                default=DEFAULT_STRENGTH,
                suffix=" %",
                tip="How far toward the smoothed result to go. 0 changes nothing.",
                slider=True,
            ),
            IntOption(
                name="tolerance",
                label="Tolerance",
                minimum=TOLERANCE_RANGE[0],
                maximum=TOLERANCE_RANGE[1],
                default=DEFAULT_TOLERANCE,
                suffix=" %",
                tip=(
                    "How far apart two neighbouring colours may be and still count "
                    "as the same, so a nearly flat area (a JPEG import, a lightly "
                    "noised fill) is treated as flat. 0 % compares exactly. "
                    "Stair-steps compares pairs of pixels; Along edges measures how "
                    "strong each edge is, which noise pushes higher, so it needs a "
                    "higher setting to ignore the same noise."
                ),
                slider=True,
            ),
            IntOption(
                name="reach",
                label="Reach",
                minimum=REACH_RANGE[0],
                maximum=REACH_RANGE[1],
                default=DEFAULT_REACH,
                suffix=" px",
                tip=(
                    "Along edges only: how far along an edge to average. A longer "
                    "reach smooths shallower stair-steps."
                ),
                slider=True,
            ),
            ChoiceOption(
                name="edges",
                label="Edges",
                choices=EDGES_CHOICES,
                default=DEFAULT_EDGES,
                tip=(
                    "Which edges to smooth. Outline only smooths the shape's edge "
                    "against transparency and leaves colour edges inside it crisp; "
                    "Inside only smooths those colour edges and leaves the outline "
                    "crisp."
                ),
            ),
            BoolOption(
                name="wrap",
                label="Wrap around edges",
                default=DEFAULT_WRAP,
                tip=(
                    "Treat the image as tiling, so a stair-step crossing one canvas "
                    "edge is smoothed with the pixels on the opposite edge. For "
                    "textures and flats."
                ),
            ),
        )

    def option_state(self, name: str, document=None) -> OptionState:
        """Outline only greyed on an indexed document, and the shown value
        moved off it, the shape Curves gives its Alpha mode: a greyed entry
        alone would leave the combo reading Outline only while the run did
        All edges."""
        value = self.option(name)
        if name != "edges" or document is None or document.palette is None:
            return OptionState(True, value)
        shown = DEFAULT_EDGES if value == EDGES_OUTLINE else value
        return OptionState(
            True, shown, disabled_choices=((EDGES_OUTLINE, OUTLINE_ON_INDEXED_REASON),)
        )

    def _settings(self, values, document) -> dict:
        """The values this run uses on `document`. Every read falls back to
        the schema default, since a direct call can pass fewer keys than the
        schema declares (an older macro step held Strength alone).

        Outline only is coerced to All edges on an indexed document here as
        well as in `option_state`: a dialog accepted without touching the
        combo hands back the stored value it never displayed."""
        edges = self.find_option("edges").clamp(values.get("edges", DEFAULT_EDGES))
        if edges == EDGES_OUTLINE and document.palette is not None:
            edges = DEFAULT_EDGES
        return {
            "method": self.find_option("method").clamp(values.get("method", DEFAULT_METHOD)),
            "strength": int(values.get("strength", DEFAULT_STRENGTH)),
            "tolerance": self.find_option("tolerance").clamp(
                values.get("tolerance", DEFAULT_TOLERANCE)
            ),
            "reach": self.find_option("reach").clamp(values.get("reach", DEFAULT_REACH)),
            "edges": edges,
            "wrap": bool(values.get("wrap", DEFAULT_WRAP)),
        }

    def _kernel(self, values, document):
        """`(kernel, radius, edge)` for the seam: the one builder both
        `apply` and the preview run."""
        settings = self._settings(values, document)
        edge = EdgeBehaviour.WRAP if settings["wrap"] else EdgeBehaviour.CLAMP
        radius = method_reach(settings["method"], settings["reach"])
        options = {
            "method": settings["method"],
            "tolerance": settings["tolerance"],
            "reach": settings["reach"],
            "edges": settings["edges"],
        }
        if document.palette is None:
            smooth = antialias_kernel(settings["strength"], **options)
        else:
            smooth = indexed_antialias_kernel(document.palette, settings["strength"], **options)
        kernel = tiled(
            unplaced(smooth),
            radius=radius,
            edge=edge,
            tile=TILE,
        )
        return kernel, radius, edge

    def preview_window(self, values, document):
        kernel, radius, edge = self._kernel(values, document)
        return kernel_preview(document, kernel, radius=radius, edge=edge)

    def apply(self, document, values) -> bool:
        kernel, radius, edge = self._kernel(values, document)
        return apply_kernel(document, kernel, radius=radius, edge=edge, description="Anti-alias")


__all__ = [
    "OUTLINE_ON_INDEXED_REASON",
    "AntialiasOperation",
    "antialias_kernel",
    "indexed_antialias_kernel",
]
