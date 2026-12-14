"""Outline: a solid ring of one colour around the opaque region, or inside it.

**Not Paint.NET's built-in edge-enhancement effect of the same name.** That
program's "Outline" sharpens existing edges in place; this one adds new
pixels around the opaque region's boundary, so anyone porting knowledge from
that program by name alone would reach for the wrong mental model here.

The opaque mask is computed the same way `ops/morphology.py` computes it:
indexed reads the palette's `opaque_lut`, so every alpha-0 entry is
transparent, not only the lowest; truecolour reads the alpha channel.

**The shape is the opaque mask, optionally narrowed** to pixels at least as
opaque as a threshold, or at least as bright, or darker than it (Rec.601
luma, looked up per palette entry on an indexed document, so nothing is
requantised). Every narrowed shape is ANDed with the opaque mask, so a
transparent pixel is never shape whatever RGB it hides, and Alpha at
threshold 0 is simply Opaque.

**Position.** Outside, the default, is the ring a dilate would add,
`grow(shape) & ~shape`, and **shape pixels are never touched** (Inner lines
aside, below): the ring goes around the shape, not over it. Under a
luminance shape that ring may cover opaque pixels outside the shape, which
is the point of that mode.
Inside is the band an erode would take away, `shape & ~shrink(shape)`, and
**only shape pixels are touched**. A cell past the canvas counts as
transparent there, as Morphology's erode already treats it, so a shape
pixel on the canvas border is ringed: a fully opaque canvas gets a border
ring under Inside.

**Thickness maps to the structuring element as `size = 2 * Thickness + 1`**,
so the ring is exactly `Thickness` pixels wide on every side; the option is
capped at 15 so the largest structuring element (31, at Thickness 15) matches
`ops/morphology.py`'s own `SIZE_RANGE` cap. Thickness 0 draws no ring at all,
which is only useful with Fill interior.

**Corners.** Square grows and shrinks by a square, so the ring's corners are
filled. Cut grows and shrinks `Thickness` times by a 3x3 cross, a diamond in
city-block distance: at Thickness 1 the ring meets the shape edge to edge
only, with no diagonal corner pixel, the pixel-art outline.

**Fill interior** adds the shape itself to the band, so the result is a
silhouette in the outline colour; at Thickness 0 it is the silhouette alone.
Drop Shadow at Distance 0, Radius 0 and Opacity 100 with Only Draw Shadow is
the other route to the same silhouette.

**The fill is a direct set, not a composite.** A drop shadow composites
because it has to soften and blend against what is already there; an outline
is a solid ring of one flat colour with nothing to blend towards, so setting
the ring's pixels outright is the correct answer, not a shortcut.

**The colour is two declared options, not one**, because an option's type
cannot vary by document kind: `outline_index` (a palette index) is live on
an indexed document, `outline_colour` (an RGBA value) is live on a
truecolour one, and `option_state` greys whichever does not apply while
still reporting the value actually stored, the same arrangement the Brush's
edge combo uses for the same reason.

**Darkened neighbour** colours each ring pixel as a darker shade of the
shape pixel it rings: the nearest one outside, the pixel itself inside,
scaled towards black by Darken and keeping that pixel's own alpha. On an
indexed document the shade is the palette entry nearest the darkened colour,
from a lookup built once over the whole palette with fully transparent
entries left out of the search. Only ring and inner-line cells are written, and each gets
an existing index, so no pixel is requantised: indices stay authoritative.
Fill interior does not apply under it (darkening a whole shape is
Brightness, not an outline), so `_settings` coerces it off for every run.

**Inner lines** adds, to whichever band Position draws, every shape cell
within the ring's own structuring element (Thickness and Corners) of a
lighter shape cell: the darker side of each boundary between two colours,
Rec.601 luma compared as floats, so two different colours of equal luma draw
on neither side. At Thickness 1 with Cut corners that is the four edge
neighbours. Under One colour a neighbour already in the outline colour (the
same index on an indexed document, the same RGBA on a truecolour one) is not
a lighter neighbour, so finished lines do not spawn more. The lines are shape
pixels, so under Outside they paint over the shape, as Fill interior does.
Beyond Thickness 1 the reach is the plain structuring element, so it may
span a transparent gap between two shapes. Under Darkened neighbour each
line pixel takes a darker shade of itself. Position Inside, Thickness 1,
Cut, One colour and Inner lines together give the classic pixel-art finish
of an edge line plus lines between colour regions. One deliberate difference from rules that ignore
outline-coloured neighbours entirely: Inside's edge ring still forms beside a
transparent neighbour whose RGBA equals the outline colour, which only
matters when the outline colour is itself fully transparent.

**Every new option is read with its default**, so a macro step recorded
before it existed applies exactly as it did then.

**Runs in index space, and does not refuse under a selection.** Like
Morphology, this writes an existing or chosen index/alpha value rather than
inventing a colour between palette entries, so a selection narrows it
exactly as it narrows a brush stroke; `refuse_indexed_selection` would be
wrong here, not merely unnecessary.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from daubed.core.geometry import Rect
from daubed.core.options import (
    BoolOption,
    ChoiceOption,
    ColourOption,
    IndexOption,
    IntOption,
    OptionState,
)
from daubed.core.palette_ops import luma_values
from daubed.ops.base import CATEGORY_EDGES, MENU_EFFECTS, Availability, Operation
from daubed.ops.kernel import EdgeBehaviour, apply_kernel, kernel_preview, unplaced
from daubed.ops.morphology import (
    dilate_mask,
    dilate_mask_cross,
    dilate_values,
    dilate_values_cross,
    erode_mask,
    erode_mask_cross,
    nearest_opaque_fill,
)

DEFAULT_THICKNESS = 1
THICKNESS_RANGE = (0, 15)  # size = 2*15+1 = 31, matching morphology's SIZE_RANGE cap

POSITION_OUTSIDE = "outside"
POSITION_INSIDE = "inside"
POSITION_CHOICES = ((POSITION_OUTSIDE, "Outside"), (POSITION_INSIDE, "Inside"))

CORNERS_SQUARE = "square"
CORNERS_CUT = "cut"
CORNERS_CHOICES = ((CORNERS_SQUARE, "Square"), (CORNERS_CUT, "Cut"))

SHAPE_OPAQUE = "opaque"
SHAPE_ALPHA = "alpha"
SHAPE_LUMA_ABOVE = "luma_above"
SHAPE_LUMA_BELOW = "luma_below"
SHAPE_CHOICES = (
    (SHAPE_OPAQUE, "Opaque pixels"),
    (SHAPE_ALPHA, "Alpha at least"),
    (SHAPE_LUMA_ABOVE, "Luminance at least"),
    (SHAPE_LUMA_BELOW, "Luminance below"),
)
DEFAULT_THRESHOLD = 128

COLOUR_FLAT = "flat"
COLOUR_DARKENED = "darkened"
COLOUR_MODE_CHOICES = ((COLOUR_FLAT, "One colour"), (COLOUR_DARKENED, "Darkened neighbour"))
DEFAULT_DARKEN = 50

DEFAULT_INDEX = 0
DEFAULT_COLOUR = (0, 0, 0, 255)

#: Why the "wrong" half of the colour pair is greyed. Short, for a hovering
#: tooltip, the way `tools/brush.py`'s own forced-option reason is.
INDEX_OPTION_UNAVAILABLE_REASON = (
    "This document is truecolour: the outline uses the RGBA colour option instead."
)
COLOUR_OPTION_UNAVAILABLE_REASON = (
    "This document is indexed: the outline uses the palette-index option instead."
)


def _validity(read_rect: Rect, size) -> np.ndarray:
    """Which cells of a `read_rect`-shaped window actually lie inside a
    `size`-shaped canvas, filtering out `CLAMP`'s repeated edge pixel so an
    opaque edge pixel cannot dilate outward as if its own clamped copy were a
    real neighbour. See `ops/morphology.py`'s own `_validity` for the same
    reasoning; duplicated rather than imported since it is private there."""
    rows = np.arange(read_rect.y, read_rect.y + read_rect.h)
    cols = np.arange(read_rect.x, read_rect.x + read_rect.w)
    row_ok = (rows >= 0) & (rows < size.h)
    col_ok = (cols >= 0) & (cols < size.w)
    return row_ok[:, None] & col_ok[None, :]


@dataclass(frozen=True)
class _Settings:
    """Everything the kernel reads, resolved once from the values."""

    thickness: int
    inside: bool
    cut: bool
    fill_interior: bool
    shape: str
    threshold: int
    darkened: bool
    darken: int
    inner_lines: bool = False

    @property
    def size(self) -> int:
        return 2 * self.thickness + 1


def _grow(shape: np.ndarray, settings: _Settings) -> np.ndarray:
    if settings.cut:
        return dilate_mask_cross(shape, settings.thickness)
    return dilate_mask(shape, width=settings.size, height=settings.size)


def _shrink(shape: np.ndarray, settings: _Settings) -> np.ndarray:
    if settings.cut:
        return erode_mask_cross(shape, settings.thickness)
    return erode_mask(shape, width=settings.size, height=settings.size)


def _inner(shape: np.ndarray, luma: np.ndarray, eligible: np.ndarray, settings: _Settings):
    """Inner lines: the shape cells within the ring's own structuring element
    of an eligible cell with strictly greater luma, so the darker side of
    every boundary between two colours. Equal luma draws on neither side."""
    key = np.where(eligible, luma, -1.0)
    if settings.cut:
        reach = dilate_values_cross(key, settings.thickness, floor=-1.0)
    else:
        reach = dilate_values(key, width=settings.size, height=settings.size)
    return shape & (reach > luma)


def _band(shape: np.ndarray, settings: _Settings, inner=None) -> np.ndarray:
    """The cells the outline writes: the ring, plus the shape itself under
    Fill interior, plus any `inner` lines."""
    if settings.inside:
        if settings.fill_interior:
            return shape.copy()
        band = shape & ~_shrink(shape, settings)
    else:
        band = _grow(shape, settings) & ~shape
        if settings.fill_interior:
            band |= shape
    if inner is not None:
        band |= inner
    return band


def _entry_luts(palette) -> tuple[np.ndarray, np.ndarray]:
    """Per-index alpha and Rec.601 luma, padded to 256 entries, built once
    per run rather than per tile."""
    entries = np.zeros((256, 4), dtype=np.uint8)
    entries[: len(palette)] = palette.entries
    return entries[:, 3], luma_values(entries[:, :3])


def _shape(window: np.ndarray, opaque: np.ndarray, settings: _Settings, luts) -> np.ndarray:
    """Which cells count as the shape: the opaque ones, narrowed by the
    chosen alpha or luminance threshold. Always a subset of `opaque`, so a
    transparent pixel is never shape whatever colour it hides.

    On an indexed document (`luts` from `_entry_luts`) the alpha and luma
    are looked up per palette entry, so nothing is requantised to answer it.
    """
    if settings.shape == SHAPE_OPAQUE:
        return opaque
    if luts is not None:
        values = window[:, :, 0]
        alpha = luts[0][values]
        luma = luts[1][values]
    else:
        alpha = window[:, :, 3]
        luma = luma_values(window[:, :, :3])
    if settings.shape == SHAPE_ALPHA:
        test = alpha >= settings.threshold
    elif settings.shape == SHAPE_LUMA_ABOVE:
        test = luma >= settings.threshold
    else:
        test = luma < settings.threshold
    return opaque & test


def darkened(rgb: np.ndarray, darken: int) -> np.ndarray:
    """`rgb` scaled towards black by `darken` percent, rounded half up."""
    scaled = rgb.astype(np.float64) * (1.0 - darken / 100.0)
    return np.clip(np.floor(scaled + 0.5), 0, 255).astype(np.uint8)


def darker_indices(palette, darken: int) -> np.ndarray:
    """For every palette index, the index nearest its colour darkened by
    `darken` percent, as a 256-entry lookup. Built once per run.

    The search leaves out fully transparent entries, so a ring never
    punches a hole where a transparent entry happens to share a dark colour
    (the transparent index, usually 247 on Doom's palette, can
    duplicate an opaque colour).
    Where the palette has no darker shade near a colour, the nearest may be
    that colour's own index, and the ring simply takes that colour.
    """
    targets = darkened(np.asarray(palette.entries[:, :3]), darken)
    lookup = np.arange(256, dtype=np.uint8)
    lookup[: len(palette)] = palette.nearest_indices(targets)
    return lookup


def _outline_kernel(document_size, *, settings: _Settings, fill, palette, darker=None):
    """The whole of Outline as one placed kernel over whatever window it is
    handed, `ops/morphology.py`'s shape: `_validity` needs the window's
    absolute rect, and the seam crops and masks the result.

    Under Darkened neighbour each band cell takes its colour from a shape
    pixel: the nearest one (Chebyshev, within the ring's own reach) for an
    Outside ring, and the cell itself for an Inside one or an inner line
    (`nearest_opaque_fill` already answers a shape cell with itself).
    `darker` is `darker_indices` on an indexed document."""
    opaque_lut = None if palette is None else palette.opaque_lut
    luts = None if palette is None else _entry_luts(palette)

    def _kernel(window: np.ndarray, rect: Rect) -> np.ndarray:
        valid = _validity(rect, document_size)
        if palette is not None:
            values = window[:, :, 0]
            opaque = valid & opaque_lut[values]
        else:
            values = window
            opaque = valid & (window[:, :, 3] != 0)
        shape = _shape(window, opaque, settings, luts)
        inner = None
        if settings.inner_lines:
            if palette is not None:
                luma = luts[1][values]
                eligible = shape if settings.darkened else shape & (values != fill)
            else:
                luma = luma_values(window[:, :, :3])
                eligible = shape if settings.darkened else shape & ~(window == fill).all(axis=2)
            inner = _inner(shape, luma, eligible, settings)
        band = _band(shape, settings, inner)
        result = window.copy()
        if not settings.darkened:
            result[band] = fill
            return result
        if settings.inside:
            source = values
        else:
            source = nearest_opaque_fill(values, shape, width=settings.size, height=settings.size)
        if palette is not None:
            result[band, 0] = darker[source[band]]
        else:
            result[band, :3] = darkened(source[band][:, :3], settings.darken)
            # It is that pixel, darker: its own alpha, not the opaque default.
            result[band, 3] = source[band][:, 3]
        return result

    return _kernel


class OutlineOperation(Operation):
    name = "outline"
    title = "Outline..."
    help_page = "09-changing-the-whole-image"
    menu = MENU_EFFECTS
    category = CATEGORY_EDGES
    icon = "effect-outline"
    presets = True
    status_tip = (
        "Add a ring of one colour around the shape or just inside its edge, "
        "and optionally along the lines between colours. The palette is "
        "untouched."
    )

    def options_schema(self):
        minimum, maximum = THICKNESS_RANGE
        return (
            ChoiceOption(
                name="position",
                label="Position",
                choices=POSITION_CHOICES,
                default=POSITION_OUTSIDE,
                tip=(
                    "Outside rings the shape without touching it (Inner lines "
                    "aside); Inside draws the ring over the shape's own edge pixels."
                ),
            ),
            IntOption(
                name="thickness",
                label="Thickness",
                minimum=minimum,
                maximum=maximum,
                default=DEFAULT_THICKNESS,
                suffix=" px",
                tip="How many pixels wide the ring is. 0 draws no ring.",
                slider=True,
            ),
            ChoiceOption(
                name="corners",
                label="Corners",
                choices=CORNERS_CHOICES,
                default=CORNERS_SQUARE,
                tip=(
                    "Square fills the ring's corners; Cut leaves them out, so a "
                    "one-pixel ring touches the shape only edge to edge."
                ),
            ),
            BoolOption(
                name="inner_lines",
                label="Inner lines",
                default=False,
                tip=(
                    "Also draw a line on the darker side wherever two colours of "
                    "the shape meet."
                ),
            ),
            ChoiceOption(
                name="shape",
                label="Shape from",
                choices=SHAPE_CHOICES,
                default=SHAPE_OPAQUE,
                tip=(
                    "Which pixels the outline goes around: every opaque one, or "
                    "only those at least as opaque, as bright, or darker than the "
                    "threshold."
                ),
            ),
            IntOption(
                name="threshold",
                label="Threshold",
                minimum=0,
                maximum=255,
                default=DEFAULT_THRESHOLD,
                tip="The alpha or luminance the shape is cut at.",
                slider=True,
            ),
            ChoiceOption(
                name="colour_mode",
                label="Colour",
                choices=COLOUR_MODE_CHOICES,
                default=COLOUR_FLAT,
                tip=(
                    "One colour fills the ring with the colour below; Darkened "
                    "neighbour gives each ring pixel a darker shade of the shape "
                    "pixel beside it."
                ),
            ),
            IndexOption(
                name="outline_index",
                label="Outline index",
                minimum=0,
                maximum=255,
                default=DEFAULT_INDEX,
                tip="The palette index the ring is filled with, on an indexed document.",
            ),
            ColourOption(
                name="outline_colour",
                label="Outline colour",
                default=DEFAULT_COLOUR,
                tip="The RGBA colour the ring is filled with, on a truecolour document.",
            ),
            IntOption(
                name="darken",
                label="Darken by",
                minimum=0,
                maximum=100,
                default=DEFAULT_DARKEN,
                suffix=" %",
                tip="How much darker than the neighbouring shape pixel the ring is.",
                slider=True,
                gradient="darken",
            ),
            BoolOption(
                name="fill_interior",
                label="Fill interior",
                default=False,
                tip="Fill the shape itself too, for a solid silhouette.",
            ),
        )

    def option_state(self, name: str, document=None) -> OptionState:
        """Grey whichever half of the colour pair does not apply to `document`.

        Mirrors `tools/brush.py`'s own `option_state` override: check the
        names this operation cares about, defer to the base behaviour for
        everything else, including when `document` is `None` (the
        zero-document construction path), where neither half of the pair can
        be said to be wrong yet.
        """
        if name == "outline_index" and document is not None and document.palette is None:
            return OptionState(False, self.option(name), reason=INDEX_OPTION_UNAVAILABLE_REASON)
        if name == "outline_colour" and document is not None and document.palette is not None:
            return OptionState(False, self.option(name), reason=COLOUR_OPTION_UNAVAILABLE_REASON)
        return super().option_state(name, document)

    def availability(self, document) -> Availability:
        # A pixel edit a selection genuinely narrows, exactly like
        # Morphology: this must not call refuse_indexed_selection.
        return Availability(True)

    @staticmethod
    def _settings(values) -> _Settings:
        minimum, maximum = THICKNESS_RANGE
        thickness = max(minimum, min(maximum, int(values.get("thickness", DEFAULT_THICKNESS))))
        darkened = values.get("colour_mode", COLOUR_FLAT) == COLOUR_DARKENED
        return _Settings(
            thickness=thickness,
            inside=values.get("position", POSITION_OUTSIDE) == POSITION_INSIDE,
            cut=values.get("corners", CORNERS_SQUARE) == CORNERS_CUT,
            # Fill interior does nothing under Darkened, so it is coerced off here.
            fill_interior=bool(values.get("fill_interior", False)) and not darkened,
            shape=values.get("shape", SHAPE_OPAQUE),
            threshold=int(values.get("threshold", DEFAULT_THRESHOLD)),
            darkened=darkened,
            darken=max(0, min(100, int(values.get("darken", DEFAULT_DARKEN)))),
            inner_lines=bool(values.get("inner_lines", False)),
        )

    def _kernel(self, values, document):
        """`(kernel, radius, edge)` for the seam. The one builder both `apply`
        and the preview run."""
        settings = self._settings(values)
        palette = document.palette
        darker = None
        if palette is not None:
            index = int(values.get("outline_index", DEFAULT_INDEX))
            fill = np.uint8(max(0, min(len(palette) - 1, index)))
            if settings.darkened:
                if not (palette.alphas != 0).any():
                    # No entry is eligible for the darker-shade search, and
                    # no pixel is really opaque, so there is nothing to ring.
                    return unplaced(lambda window: window.copy()), 0, EdgeBehaviour.CLAMP
                darker = darker_indices(palette, settings.darken)
        else:
            fill = np.array(values.get("outline_colour", DEFAULT_COLOUR), dtype=np.uint8)
        kernel = _outline_kernel(
            document.size, settings=settings, fill=fill, palette=palette, darker=darker
        )
        return kernel, settings.size // 2, EdgeBehaviour.CLAMP

    def preview_window(self, values, document):
        kernel, radius, edge = self._kernel(values, document)
        return kernel_preview(document, kernel, radius=radius, edge=edge)

    def apply(self, document, values) -> bool:
        kernel, radius, edge = self._kernel(values, document)
        return apply_kernel(document, kernel, radius=radius, edge=edge, description="Outline")


__all__ = ["OutlineOperation", "darkened"]
