"""Text styling: an outline, a drop shadow and an outer glow drawn from the
rendered glyph coverage, as pure functions over numpy arrays.

**A styled block is a stack of passes, bottom to top: shadow, glow, outline,
fill.** Each pass is a coverage over one shared window plus the paint it
lands in. The shadow and the glow are cast from the outlined shape (the
larger of fill and outline, which is the outline's own coverage, since it is
never smaller than the fill), so an outline throws its shadow with the
letters rather than leaving them to cast one inside it.

**Coverage is uint8 0..255 throughout.** The glyph render and the uint8 blur
both produce only whole steps of 1/255 already, so holding them as bytes loses
nothing and quarters the memory of a float32 window, which matters once
mirror or tile copies spread a block across the image. Convert to float per
part, at the moment of compositing, not before.

**The shadow and glow blur is approximate from radius 16 up.** Below it the
blur is the Blur effect's own Gaussian in float32, matching it to the level.
From 16 it runs on a box-downsampled copy and upsamples back
(`_decimated_blur`), within 3 levels of the exact blur: at radius 32 on a
256 px line the exact one cost about 100 ms, more than a live preview can
spend, and the approximation about 10.

**Outline geometry is grey morphology, so hard text stays exactly 0 and
255.** Outside grows the glyph and draws the grown coverage under it, so an
anti-aliased edge has no seam between fill and outline. Inside leaves the
outline at the glyph's own coverage and erodes the fill instead. Centre
splits the width, the odd pixel going out. Erosion is the dilation of the
complement (`255 - dilate(255 - x)`) over a zero margin, so the edge of the
array never reads as more glyph. Round corners dilate by a disc, which at
width 1 is the four-neighbour cross; Square dilates by a square, which adds
the diagonals.

**A pass whose paint is fully transparent is dropped**, as if switched off: a
clear outline neither draws nor erodes the fill under Inside. The text is
styled when at least one outline, shadow or glow pass survives, or the fill
is a gradient with an end that is not clear; otherwise
`style` returns None and the caller keeps its unstyled path. A styled block
with a clear fill is hollow: the fill pass is dropped and its coverage
knocks out every pass below it (`k * (255 - fill) / 255`), so the glyph
interior keeps the layer's own pixels on both kinds of image, rather than
cutting holes as unstyled clear text does.

**Truecolour lands the stack once, as one source.** The passes compose by
straight-alpha "over" into a colour and an alpha `A`, beside the union
coverage `K = 1 - prod(1 - k)`. A feathered selection scales `K` (and `A`
with it) once, after stacking: scaled per pass, two full passes at half
selection would land 0.75 rather than 0.5, and the feather would read as
stronger wherever styles overlap. Normal and the layer modes composite
`Stacked.source` (alpha `A`); Overwrite blends `Stacked.colour` (alpha
`A / K`) through `Stacked.coverage` (`K`). The colours a pass carries may be a
single RGBA or a per-pixel `(h, w, 4)` array, so a fill whose colour varies
across the block needs no second path. Indexed images do not stack at all:
each pass stipples and writes its own index, a later pass winning.

**A vertical gradient fill ramps each line over its own metric box**, top
row the primary, last box row the end paint, so every line of a block starts
at the primary rather than the block sharing one ramp. It travels as a uint8
ramp-position map beside the coverages (`StyledText.ramp`), padded, cropped
and copied exactly as they are, and turns into paint only per part
(`pass_paint`): truecolour lerps RGBA in sRGB, straight alpha; indexed rounds
to an index between the two, so a contiguous palette ramp gives banded rows
and nothing is requantised. A gradient is a style by itself, so it takes
this path even with no outline, shadow or glow; it counts as a clear fill
only when both its ends are clear.

**The window is each pass at its own reach, then cropped.** The outline
grows by its width, the glow by its spread plus blur radius, the shadow by
its blur and then moves by its offset; the window is the union of those
rects and is cropped to the bounding box of nonzero coverage, so the block a
caller hit-tests is exactly what lands, shadow included.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np

from daubed.core.geometry import Point, Rect
from daubed.ops.blur import gaussian_weights
from daubed.ops.morphology import dilate_values, dilate_values_disc

POSITION_OUTSIDE = "outside"
POSITION_CENTRE = "centre"
POSITION_INSIDE = "inside"
POSITION_CHOICES = (
    (POSITION_OUTSIDE, "Outside"),
    (POSITION_CENTRE, "Centre"),
    (POSITION_INSIDE, "Inside"),
)

CORNERS_SQUARE = "square"
CORNERS_ROUND = "round"
CORNERS_CHOICES = ((CORNERS_SQUARE, "Square"), (CORNERS_ROUND, "Round"))

PASS_SHADOW = "shadow"
PASS_GLOW = "glow"
PASS_OUTLINE = "outline"
PASS_FILL = "fill"
#: Bottom to top.
PASS_ORDER = (PASS_SHADOW, PASS_GLOW, PASS_OUTLINE, PASS_FILL)

FILL_SOLID = "solid"
FILL_VERTICAL = "vertical"
FILL_CHOICES = ((FILL_SOLID, "Solid"), (FILL_VERTICAL, "Vertical gradient"))

OUTLINE_WIDTH_RANGE = (1, 15)
SHADOW_OFFSET_RANGE = (-64, 64)
SHADOW_BLUR_RANGE = (0, 20)
GLOW_SPREAD_RANGE = (0, 15)
GLOW_RADIUS_RANGE = (1, 32)
OPACITY_RANGE = (0, 100)

#: Every style option's default, by option name: what the Text tool's schema
#: declares, and the names `TextStyle.from_options` reads.
OPTION_DEFAULTS: dict[str, Any] = {
    "fill": FILL_SOLID,
    "fill_end_colour": (0, 0, 0, 255),
    "fill_end_index": 0,
    "outline": False,
    "outline_width": 1,
    "outline_position": POSITION_OUTSIDE,
    "outline_corners": CORNERS_ROUND,
    "shadow": False,
    "shadow_x": 2,
    "shadow_y": 2,
    "shadow_blur": 0,
    "shadow_opacity": 100,
    "shadow_colour": (0, 0, 0, 255),
    "shadow_index": 0,
    "glow": False,
    "glow_spread": 1,
    "glow_radius": 4,
    "glow_opacity": 100,
    "glow_colour": (255, 255, 255, 255),
    "glow_index": 0,
}


@dataclass(frozen=True)
class Paint:
    """What a pass lands in: an RGBA tuple on a truecolour image, a palette
    index on an indexed one, with the alpha that decides whether it is clear
    (the colour's own, or the palette entry's)."""

    value: Any
    alpha: int

    @classmethod
    def rgba(cls, colour) -> Paint:
        rgba = tuple(int(channel) for channel in colour)
        return cls(rgba, rgba[3])

    @classmethod
    def index(cls, index: int, alphas) -> Paint:
        """Index `index` of a palette whose per-entry alphas are `alphas`,
        clamped to its last entry as the Drop Shadow effect clamps its own: a
        stored index outlives the palette it was picked from, and writing one
        past the end would put a pixel outside the palette."""
        index = max(0, min(len(alphas) - 1, int(index)))
        return cls(index, int(alphas[index]))

    @property
    def clear(self) -> bool:
        return self.alpha == 0


@dataclass(frozen=True)
class TextStyle:
    """The style options as plain values, plus the paint for each pass."""

    fill_paint: Paint
    outline_paint: Paint
    shadow_paint: Paint
    glow_paint: Paint
    #: The gradient's bottom colour; read only when `fill` is `FILL_VERTICAL`.
    fill_end_paint: Paint | None = None
    fill: str = FILL_SOLID
    outline: bool = False
    outline_width: int = 1
    outline_position: str = POSITION_OUTSIDE
    outline_corners: str = CORNERS_ROUND
    shadow: bool = False
    shadow_x: int = 2
    shadow_y: int = 2
    shadow_blur: int = 0
    shadow_opacity: int = 100
    glow: bool = False
    glow_spread: int = 1
    glow_radius: int = 4
    glow_opacity: int = 100

    @classmethod
    def from_options(
        cls,
        option: Callable[[str], Any],
        *,
        fill: Paint,
        outline: Paint,
        palette_alphas=None,
    ) -> TextStyle:
        """The style a tool's `option` lookup describes. `fill` and `outline`
        are the drawing colours (primary and secondary); the shadow, glow and
        gradient-end paints come from the options, their index option when
        `palette_alphas` is given (an indexed image) and their colour option
        otherwise. Every name it reads must answer: a missing one raises
        rather than reading as off, so a misspelling cannot hide."""
        read = option

        def paint(prefix: str) -> Paint:
            if palette_alphas is not None:
                return Paint.index(read(f"{prefix}_index"), palette_alphas)
            return Paint.rgba(read(f"{prefix}_colour"))

        return cls(
            fill_paint=fill,
            outline_paint=outline,
            shadow_paint=paint("shadow"),
            glow_paint=paint("glow"),
            fill_end_paint=paint("fill_end"),
            fill=str(read("fill")),
            outline=bool(read("outline")),
            outline_width=int(read("outline_width")),
            outline_position=str(read("outline_position")),
            outline_corners=str(read("outline_corners")),
            shadow=bool(read("shadow")),
            shadow_x=int(read("shadow_x")),
            shadow_y=int(read("shadow_y")),
            shadow_blur=int(read("shadow_blur")),
            shadow_opacity=int(read("shadow_opacity")),
            glow=bool(read("glow")),
            glow_spread=int(read("glow_spread")),
            glow_radius=int(read("glow_radius")),
            glow_opacity=int(read("glow_opacity")),
        )

    @property
    def gradient(self) -> bool:
        return self.fill == FILL_VERTICAL and self.fill_end_paint is not None

    @property
    def fill_clear(self) -> bool:
        """A clear fill draws nothing: a gradient's only when both ends are clear."""
        if self.gradient and not self.fill_end_paint.clear:
            return False
        return self.fill_paint.clear


@dataclass(frozen=True, eq=False)
class Pass:
    """One layer of a styled block: `coverage` (uint8, the block's shape) in
    `paint`. `name` is one of `PASS_ORDER`. A gradient fill also carries
    `end`, the paint at ramp position 255 (`paint` being the one at 0)."""

    name: str
    coverage: np.ndarray
    paint: Paint
    end: Paint | None = None


@dataclass(frozen=True, eq=False)
class StyledText:
    """A styled block: its passes bottom to top over one window, where that
    window's top-left sits relative to the text's anchor (`offset`, as the
    glyph render reports its own), and `union`, the per-pixel maximum of the
    passes, nonzero exactly where something lands. `hollow` says the fill was
    clear and knocked out what lies under it.

    Not `Stacked.union`: that is `1 - prod(1 - k)`, nonzero at the same
    pixels but larger where soft passes overlap; this one is for bounds.

    `ramp` is a gradient fill's uint8 ramp-position map over the same window
    (0 the fill's top colour, 255 its end), None for a solid fill."""

    passes: tuple[Pass, ...]
    offset: Point
    union: np.ndarray
    hollow: bool
    ramp: np.ndarray | None = None

    @property
    def shape(self) -> tuple[int, int]:
        return self.union.shape

    def coverages(self) -> tuple[np.ndarray, ...]:
        return tuple(layer.coverage for layer in self.passes)

    def arrays(self) -> tuple[np.ndarray, ...]:
        """Every per-pixel array that travels through the copies: the
        coverages, then the ramp when there is one (`split` undoes it)."""
        if self.ramp is None:
            return self.coverages()
        return self.coverages() + (self.ramp,)

    def split(self, arrays) -> tuple[tuple[np.ndarray, ...], np.ndarray | None]:
        """`arrays` (as `arrays()` lists them, copied or cropped) back into
        the pass coverages and the ramp."""
        arrays = tuple(arrays)
        if self.ramp is None:
            return arrays, None
        return arrays[:-1], arrays[-1]


def ramp_positions(laid_out) -> np.ndarray:
    """A uint8 ramp-position map over a `text_render.TextLayout`'s block.

    Each line ramps over its own metric box: its top row is 0, its last box
    row 255, rows past the box clamp. Where lines' coverages overlap, a pixel
    follows the line whose own coverage is greater there, ties going to the
    lower line. Zero wherever the block has no coverage, so a mirror or tile
    copy's empty pixels cannot raise another copy's position when the copies
    are combined by maximum.
    """
    height, width = laid_out.coverage.shape
    positions = np.zeros((height, width), dtype=np.uint8)
    best = np.full((height, width), -1.0, dtype=np.float32)
    for line in laid_out.lines:
        ink = line.ink
        if ink.is_empty:
            continue
        box = line.box
        rows = np.arange(ink.y, ink.bottom, dtype=np.float64)
        along = np.clip((rows - box.y) / max(1, box.h - 1), 0.0, 1.0)
        row_positions = np.rint(along * 255.0).astype(np.uint8)
        here = best[ink.slices()]
        # Later lines are lower, so `>=` hands them the ties.
        wins = line.coverage >= here
        here[wins] = line.coverage[wins]
        positions[ink.slices()][wins] = np.broadcast_to(row_positions[:, None], wins.shape)[wins]
    positions[laid_out.coverage == 0] = 0
    return positions


def ramp_values(start, end, positions: np.ndarray) -> np.ndarray:
    """Per-pixel paint values along a ramp from `start` (position 0) to `end`
    (255): RGBA tuples lerp per channel in sRGB with straight alpha, giving
    `positions.shape + (4,)` uint8; palette indices round to the nearest index
    between the two (either direction), giving uint8 of `positions.shape`."""
    along = positions.astype(np.float32) / np.float32(255.0)
    if isinstance(start, tuple):
        first = np.asarray(start, dtype=np.float32)
        step = np.asarray(end, dtype=np.float32) - first
        return np.rint(first + step * along[..., None]).astype(np.uint8)
    values = np.float32(start) + np.float32(int(end) - int(start)) * along
    return np.rint(values).astype(np.uint8)


def pass_paint(layer_pass: Pass, ramp: np.ndarray | None):
    """What `layer_pass` paints with over the pixels `ramp` covers: its flat
    paint value, or for a gradient fill `ramp_values` along `ramp`."""
    if layer_pass.end is None or ramp is None:
        return layer_pass.paint.value
    return ramp_values(layer_pass.paint.value, layer_pass.end.value, ramp)


def coverage_u8(coverage: np.ndarray) -> np.ndarray:
    """A glyph coverage as uint8 0..255: a 0..1 float one is rounded, which
    is exact for the k/255 values a render produces; uint8 passes through."""
    coverage = np.asarray(coverage)
    if coverage.dtype == np.uint8:
        return coverage
    return np.rint(np.clip(coverage, 0.0, 1.0) * 255.0).astype(np.uint8)


#: The radius the downsampled blur keeps, at least. Measured against the exact
#: blur, radii 8 to 32: keeping 4 strayed up to 9 levels on 64 px glyphs;
#: keeping 8, at most 2 there and on a solid block, 3 on a 256 px line.
DECIMATED_RADIUS = 8
#: From this radius up the blur runs on a box-downsampled copy (`_decimated_blur`).
DECIMATE_FROM = 2 * DECIMATED_RADIUS


def blur_coverage(coverage_u8: np.ndarray, radius: int) -> np.ndarray:
    """`coverage_u8` Gaussian-blurred by `radius` (the Blur effect's weights),
    over zeros past its edge, and grown by `radius` on every side so the
    blur's reach is kept: shape `(h + 2r, w + 2r)`. Radius 0 is a copy.

    Float32, and only over the bounding box of nonzero coverage plus the
    blur's reach: the rest of a padded window is zero going in and coming out.
    Below `DECIMATE_FROM` it is the separable Gaussian itself; from there up,
    `_decimated_blur`, within 3 levels of the exact one.
    """
    radius = int(radius)
    if radius <= 0:
        return coverage_u8.copy()
    h, w = coverage_u8.shape
    out = np.zeros((h + 2 * radius, w + 2 * radius), dtype=np.uint8)
    box = _bounds(coverage_u8 > 0)
    if box.is_empty:
        return out
    source = coverage_u8[box.slices()]
    if radius >= DECIMATE_FROM:
        blurred = _decimated_blur(source, radius)
    else:
        blurred = _separable32(np.pad(source.astype(np.float32), 2 * radius), radius)
    # The source's box, grown by the reach, is where it lands in the grown output.
    out[box.y : box.y + box.h + 2 * radius, box.x : box.x + box.w + 2 * radius] = _to_u8(blurred)
    return out


def _to_u8(values: np.ndarray) -> np.ndarray:
    """Round half up and clip, as `ops/kernel.separable` rounds."""
    return np.clip(np.floor(values + np.float32(0.5)), 0, 255).astype(np.uint8)


def _separable32(padded: np.ndarray, radius: int) -> np.ndarray:
    """The Gaussian of `radius` over a float32 array padded by `2 * radius`
    zeros on every side, cropped to the part every tap reaches: the source
    grown by `radius`. Shift and add, rows then columns."""
    weights = gaussian_weights(radius).astype(np.float32)
    taps = weights.size
    height, width = padded.shape
    across = np.zeros((height, width - taps + 1), dtype=np.float32)
    for offset, weight in enumerate(weights):
        across += weight * padded[:, offset : offset + width - taps + 1]
    down = np.zeros((height - taps + 1, across.shape[1]), dtype=np.float32)
    for offset, weight in enumerate(weights):
        down += weight * across[offset : offset + height - taps + 1]
    return down


def _decimated_blur(source: np.ndarray, radius: int) -> np.ndarray:
    """The Gaussian of a large `radius` over uint8 `source`, approximated:
    box-downsample by `step`, convolve with the same weights resampled to the
    coarse grid, then upsample bilinearly. Returns float32 shaped
    `(h + 2r, w + 2r)`.

    `step` keeps the reduced radius at `DECIMATED_RADIUS` or more. The coarse
    weights are the exact ones (`gaussian_weights`, cut at two sigma) with
    each tap shared linearly between the two coarse cells it falls between,
    which keeps that cut's shape where a fresh Gaussian at `radius / step`
    would round it off and stray further.
    """
    step = max(1, radius // DECIMATED_RADIUS)
    h, w = source.shape
    out_h, out_w = h + 2 * radius, w + 2 * radius
    # Zero margin of the reach plus two cells, rounded up to whole cells.
    margin = radius + 2 * step
    rows = -(-(h + 2 * margin) // step) * step
    cols = -(-(w + 2 * margin) // step) * step
    padded = np.zeros((rows, cols), dtype=np.float32)
    padded[margin : margin + h, margin : margin + w] = source
    reduced = padded.reshape(rows // step, step, cols // step, step).mean(axis=(1, 3))

    support = -(-radius // step) + 1
    weights = np.zeros(2 * support + 1)
    positions = np.arange(-radius, radius + 1) / step
    low = np.floor(positions).astype(np.intp)
    frac = positions - low
    np.add.at(weights, low + support, gaussian_weights(radius) * (1.0 - frac))
    np.add.at(weights, low + 1 + support, gaussian_weights(radius) * frac)
    weights = (weights / weights.sum()).astype(np.float32)
    reduced = _convolve32(np.pad(reduced, support), weights)

    # Cell i's centre sits at step * i + (step - 1) / 2; the blur's own padding shifts i.
    first = margin - radius
    ys = (np.arange(first, first + out_h) - (step - 1) / 2.0) / step + support
    xs = (np.arange(first, first + out_w) - (step - 1) / 2.0) / step + support
    return _bilinear(reduced, ys, xs)


def _convolve32(padded: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """`weights` (odd length) along both axes of a zero-padded float32 array,
    keeping its shape (the padding is the reach)."""
    taps = weights.size
    half = taps // 2
    height, width = padded.shape
    across = np.zeros_like(padded)
    for offset, weight in enumerate(weights):
        across[:, half : width - half] += weight * padded[:, offset : offset + width - taps + 1]
    down = np.zeros_like(padded)
    for offset, weight in enumerate(weights):
        down[half : height - half] += weight * across[offset : offset + height - taps + 1]
    return down


def _bilinear(grid: np.ndarray, ys: np.ndarray, xs: np.ndarray) -> np.ndarray:
    """`grid` sampled at fractional rows `ys` and columns `xs` (an outer
    product), separably; samples past its edge clamp to it."""

    def axis(coords, size):
        low = np.clip(np.floor(coords).astype(np.intp), 0, size - 2)
        frac = np.clip(coords - low, 0.0, 1.0).astype(np.float32)
        return low, frac

    row, row_frac = axis(ys, grid.shape[0])
    rows = grid[row] * (1 - row_frac)[:, None] + grid[row + 1] * row_frac[:, None]
    col, col_frac = axis(xs, grid.shape[1])
    return rows[:, col] * (1 - col_frac)[None, :] + rows[:, col + 1] * col_frac[None, :]


def outline_radii(width: int, position: str) -> tuple[int, int]:
    """`(outward, inward)` for an outline `width` wide at `position`: Centre
    puts the odd pixel outside."""
    width = int(width)
    if position == POSITION_INSIDE:
        return 0, width
    if position == POSITION_CENTRE:
        return (width + 1) // 2, width // 2
    return width, 0


def grow(values: np.ndarray, radius: int, corners: str) -> np.ndarray:
    """The grey dilation of `values` by `radius`: a disc for Round, a square
    for Square. Same shape; past the edge contributes nothing."""
    if radius <= 0:
        return values.copy()
    if corners == CORNERS_SQUARE:
        side = 2 * radius + 1
        return dilate_values(values, width=side, height=side)
    return dilate_values_disc(values, radius)


def shrink(coverage: np.ndarray, radius: int, corners: str) -> np.ndarray:
    """The grey erosion of uint8 `coverage` by `radius`, past the edge
    counting as empty: the dilation of the complement over a zero margin."""
    if radius <= 0:
        return coverage.copy()
    padded = np.pad(coverage, radius)
    grown = grow(255 - padded, radius, corners)
    return (255 - grown)[radius:-radius, radius:-radius]


def knockout(coverage: np.ndarray, fill: np.ndarray) -> np.ndarray:
    """`coverage` with the glyph's `fill` coverage taken out of it:
    `coverage * (255 - fill) / 255`, rounded, so hard text cuts exactly."""
    product = coverage.astype(np.uint32) * (255 - fill.astype(np.uint32))
    return ((product + 127) // 255).astype(np.uint8)


def _opacity(coverage: np.ndarray, opacity: int) -> np.ndarray:
    opacity = int(opacity)
    if opacity >= 100:
        return coverage
    return ((coverage.astype(np.uint32) * opacity + 50) // 100).astype(np.uint8)


def _placed(array: np.ndarray, rect: Rect, window: Rect) -> np.ndarray:
    out = np.zeros((window.h, window.w), dtype=np.uint8)
    out[rect.translated(-window.x, -window.y).slices()] = array
    return out


def _bounds(mask: np.ndarray) -> Rect:
    rows = np.flatnonzero(mask.any(axis=1))
    if rows.size == 0:
        return Rect(0, 0, 0, 0)
    cols = np.flatnonzero(mask.any(axis=0))
    return Rect.from_bounds(int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1)


def style(
    coverage: np.ndarray, offset: Point, text_style: TextStyle, ramp: np.ndarray | None = None
) -> StyledText | None:
    """The styled block for a glyph `coverage` whose top-left sits at
    `offset` from the anchor, or None when no outline, shadow or glow pass
    survives and the fill is not a visible gradient: the text is unstyled.
    `ramp` is `ramp_positions` over `coverage`, which a gradient fill needs
    (without one the fill is solid). See the module docstring."""
    gradient = text_style.gradient and ramp is not None
    fill = coverage_u8(coverage)
    h, w = fill.shape
    base = Rect(0, 0, w, h)
    fill_rect = base
    source, source_rect = fill, base
    # (name, coverage, rect, paint), bottom to top once sorted.
    layers: list[tuple[str, np.ndarray, Rect, Paint]] = []

    if text_style.outline and not text_style.outline_paint.clear:
        corners = text_style.outline_corners
        outward, inward = outline_radii(text_style.outline_width, text_style.outline_position)
        ring = grow(np.pad(fill, outward), outward, corners) if outward else fill
        ring_rect = base.expanded(outward)
        layers.append((PASS_OUTLINE, ring, ring_rect, text_style.outline_paint))
        fill = shrink(fill, inward, corners)
        # Never smaller than the eroded fill, so this is max(fill, outline).
        source, source_rect = ring, ring_rect

    if text_style.glow and not text_style.glow_paint.clear:
        spread, radius = int(text_style.glow_spread), int(text_style.glow_radius)
        spread_out = grow(np.pad(source, spread), spread, CORNERS_ROUND) if spread else source
        glow = _opacity(blur_coverage(spread_out, radius), text_style.glow_opacity)
        rect = source_rect.expanded(spread + max(radius, 0))
        layers.append((PASS_GLOW, glow, rect, text_style.glow_paint))

    if text_style.shadow and not text_style.shadow_paint.clear:
        blur = max(int(text_style.shadow_blur), 0)
        shadow = _opacity(blur_coverage(source, blur), text_style.shadow_opacity)
        dx, dy = int(text_style.shadow_x), int(text_style.shadow_y)
        rect = source_rect.expanded(blur).translated(dx, dy)
        layers.append((PASS_SHADOW, shadow, rect, text_style.shadow_paint))

    hollow = text_style.fill_clear if gradient else text_style.fill_paint.clear
    # Styled is decided before any knockout, so hollow text never turns into a hole cutter.
    # A gradient is a style of its own, unless both its ends are clear.
    if not any(layer[1].any() for layer in layers) and not (gradient and not hollow):
        return None

    window = fill_rect
    for _, _, rect, _ in layers:
        window = window.union(rect)
    fill_placed = _placed(fill, fill_rect, window)

    layers.sort(key=lambda layer: PASS_ORDER.index(layer[0]))
    placed: list[tuple[str, np.ndarray, Paint, Paint | None]] = []
    for name, array, rect, paint in layers:
        array = _placed(array, rect, window)
        if hollow:
            array = knockout(array, fill_placed)
        placed.append((name, array, paint, None))
    if not hollow:
        end = text_style.fill_end_paint if gradient else None
        placed.append((PASS_FILL, fill_placed, text_style.fill_paint, end))
    placed = [layer for layer in placed if layer[1].any()]

    union = np.zeros((window.h, window.w), dtype=np.uint8)
    for _, array, _, _ in placed:
        np.maximum(union, array, out=union)
    crop = _bounds(union > 0)
    passes = tuple(
        Pass(name, array[crop.slices()], paint, end) for name, array, paint, end in placed
    )
    ramp_window = None
    if any(layer_pass.end is not None for layer_pass in passes):
        ramp_window = _placed(np.asarray(ramp, dtype=np.uint8), fill_rect, window)[crop.slices()]
    return StyledText(
        passes=passes,
        offset=Point(offset.x + window.x + crop.x, offset.y + window.y + crop.y),
        union=union[crop.slices()],
        hollow=hollow,
        ramp=ramp_window,
    )


@dataclass(frozen=True, eq=False)
class Stacked:
    """Passes composed for a truecolour landing: straight colour `rgb`
    (0..1), stacked alpha `alpha` (`A`) and union coverage `union` (`K`),
    both 0..1 and already scaled by any feathered selection.

    Not `StyledText.union`, the passes' plain maximum used for bounds: this
    `K` is the coverage that lands."""

    rgb: np.ndarray
    alpha: np.ndarray
    union: np.ndarray

    def source(self) -> np.ndarray:
        """`(h, w, 4)` straight RGBA at alpha `A`, for `composite_source`."""
        return _rgba(self.rgb, self.alpha)

    def colour(self) -> np.ndarray:
        """`(h, w, 4)` straight RGBA at alpha `A / K` (0 where nothing
        lands), the colour Overwrite blends toward through `coverage`."""
        safe = np.where(self.union > 0.0, self.union, np.float32(1.0))
        return _rgba(self.rgb, np.where(self.union > 0.0, self.alpha / safe, np.float32(0.0)))

    def coverage(self) -> np.ndarray:
        """`K` as uint8 0..255, for `blend_through`."""
        return np.rint(np.clip(self.union, 0.0, 1.0) * 255.0).astype(np.uint8)


def _rgba(rgb: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    out = np.empty(alpha.shape + (4,), dtype=np.uint8)
    scratch = np.empty(alpha.shape, dtype=np.float32)
    # One plane at a time, through one scratch: the same arithmetic, no (h, w, 3) temporaries.
    for channel, plane in enumerate((rgb[..., 0], rgb[..., 1], rgb[..., 2], alpha)):
        np.clip(plane, 0.0, 1.0, out=scratch)
        scratch *= np.float32(255.0)
        np.rint(scratch, out=scratch)
        out[..., channel] = scratch
    return out


def stack(
    coverages: Sequence[np.ndarray], colours: Sequence, selection: np.ndarray | None = None
) -> Stacked:
    """Compose passes bottom to top by straight-alpha "over": each
    `coverages[i]` (uint8) in `colours[i]`, an RGBA 4-tuple or an `(h, w, 4)`
    uint8 array. `selection`, a uint8 0..255 feather the shape of the
    coverages, scales the union once, after stacking (module docstring)."""
    if not coverages:
        raise ValueError("stack needs at least one pass")
    shape = coverages[0].shape
    # Channel planes, updated in place: a flat colour's channels stay scalars.
    premultiplied = np.zeros((3,) + shape, dtype=np.float32)
    alpha = np.zeros(shape, dtype=np.float32)
    uncovered = np.ones(shape, dtype=np.float32)
    k = np.empty(shape, dtype=np.float32)
    a = np.empty(shape, dtype=np.float32)
    inv = np.empty(shape, dtype=np.float32)
    term = np.empty(shape, dtype=np.float32)
    for coverage, colour in zip(coverages, colours, strict=True):
        np.divide(coverage, np.float32(255.0), out=k)
        paint = np.asarray(colour, dtype=np.float32) / np.float32(255.0)
        np.multiply(paint[..., 3], k, out=a)
        np.subtract(np.float32(1.0), a, out=inv)
        for channel in range(3):
            np.multiply(paint[..., channel], a, out=term)
            premultiplied[channel] *= inv
            premultiplied[channel] += term
        alpha *= inv
        alpha += a
        np.subtract(np.float32(1.0), k, out=term)
        uncovered *= term
    union = np.subtract(np.float32(1.0), uncovered, out=uncovered)
    # Straight colour first: the selection scales how much lands, not what colour.
    inked = alpha > 0.0
    safe = np.where(inked, alpha, np.float32(1.0))
    for channel in range(3):
        premultiplied[channel] /= safe
        premultiplied[channel][~inked] = 0.0
    if selection is not None:
        if selection.dtype != np.uint8:
            raise TypeError(f"selection coverage must be uint8 0..255, got {selection.dtype}")
        scale = selection.astype(np.float32) / np.float32(255.0)
        union *= scale
        alpha *= scale
    return Stacked(rgb=np.moveaxis(premultiplied, 0, -1), alpha=alpha, union=union)


__all__ = [
    "CORNERS_CHOICES",
    "CORNERS_ROUND",
    "CORNERS_SQUARE",
    "FILL_CHOICES",
    "FILL_SOLID",
    "FILL_VERTICAL",
    "GLOW_RADIUS_RANGE",
    "GLOW_SPREAD_RANGE",
    "OPACITY_RANGE",
    "OPTION_DEFAULTS",
    "OUTLINE_WIDTH_RANGE",
    "PASS_FILL",
    "PASS_GLOW",
    "PASS_ORDER",
    "PASS_OUTLINE",
    "PASS_SHADOW",
    "POSITION_CENTRE",
    "POSITION_CHOICES",
    "POSITION_INSIDE",
    "POSITION_OUTSIDE",
    "SHADOW_BLUR_RANGE",
    "SHADOW_OFFSET_RANGE",
    "Paint",
    "Pass",
    "Stacked",
    "StyledText",
    "TextStyle",
    "blur_coverage",
    "coverage_u8",
    "grow",
    "knockout",
    "outline_radii",
    "pass_paint",
    "ramp_positions",
    "ramp_values",
    "shrink",
    "stack",
    "style",
]
