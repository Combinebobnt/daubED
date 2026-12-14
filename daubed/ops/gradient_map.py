"""Gradient Map: each colour's position, read from a chosen channel (luma by
default), looked up on a colour ramp.

Palette space on an indexed document (256 evaluations, indices untouched),
pixel space on a truecolour one, through `palette_space.apply_rgb_transform`.
Alpha is untouched either way, unless the truecolour-only path below is
taken. The ramp maths is `core/gradient_map.py`, and every option that moves
where a position lands (the input range, Offset, Repeat, Steps, Reverse)
folds into the one `GradientLookup` table, so none costs more per pixel.

**Two sources for the ramp.** Stops edited in the dialog, or a range of the
document's own palette entries, which maps the image onto a shade ramp the
palette already holds. The palette source has no meaning on a truecolour
document, so it is refused there per choice rather than greying the whole
operation, and a stored `palette` runs as `stops` (Curves' Alpha precedent).

**Every option added after the first is appended with today's behaviour as
its default.** A recorded step missing a key resolves to its default, so
each default reproduces the transform as it was before the option existed:
luma, offset 0, sRGB blending, the image's own alpha, no Smooth, no Steps,
the full input range, one copy, Mix 100. An old macro or preset replays
byte for byte.

**Writing alpha from the gradient, mapping by alpha, and dithered steps are
truecolour-only.** An indexed image's transparency is its transparent index;
writing palette alpha from a gradient (taken or multiplied) would make
entries transparent by their place on the ramp, the colour-proximity hole
indexed documents exist to avoid. A dither varies by where a pixel is, and
an indexed image is recoloured through its palette, one colour per entry.
Each is refused per choice there and runs as Keep, Luminosity and Flat
bands. Stop alpha still weights the colour blend on both kinds, so the
ramp's colours are the same everywhere. When any of them is in effect the
operation reads more than colour, so it runs through `rgba_space` and
previews as a window; a dither is a placed transform there, since it needs
each pixel's place in the document.

**Smooth needs every stop opaque and a blend without a hue angle**, so it
runs as off otherwise (the core refuses it there).

**The stops editor gets two more things from here**: the palette range as
stops it can take (`stops_sources`), so a palette's own shade ramp becomes
editable stops, and where the image lands on the gradient
(`stops_histogram`), counted with `channel_position` itself rather than the
luma histogram's rounding, which differs on thousands of colours.

**No identity guard, but Mix 0 is a no-op**, Metallize's rule: the preview is
`palette_space.unchanged` itself and `apply` records nothing. Every other
gradient is an edit, as Colorize is at saturation 0: even black to white
replaces each colour with its grey.
"""

from __future__ import annotations

from functools import partial
from typing import Any

from daubed.core import histogram
from daubed.core.gradient_map import (
    ALPHA_FROM_GRADIENT,
    ALPHA_KEEP,
    ALPHA_MULTIPLY,
    BLACK_TO_WHITE,
    CHANNEL_ALPHA,
    CHANNEL_LUMA,
    CHANNELS,
    HUE_INTERPOLATIONS,
    INTERP_HUE_LONG,
    INTERP_HUE_SHORT,
    INTERP_LINEAR,
    INTERP_OKLAB,
    INTERP_SRGB,
    REPEAT_RANGE,
    STEPS_DITHER,
    STEPS_FLAT,
    STEPS_OFF,
    GradientLookup,
    Placement,
    RampDrawing,
    StopsSource,
    build_ramp_rgba,
    channel_position,
    dithered_rgba_transform,
    drawn_ramp,
    gradient_lookup,
    landing_histogram,
    lookup_rgb_transform,
    lookup_rgba_transform,
    palette_ramp_stops,
)
from daubed.core.options import (
    BoolOption,
    ChoiceOption,
    GradientOption,
    IndexOption,
    IntOption,
    OptionState,
)
from daubed.core.posterize import LEVELS_RANGE
from daubed.ops.base import (
    CATEGORY_COLOUR,
    MENU_ADJUSTMENTS,
    WRITES_PALETTE_ON_INDEXED,
    Availability,
    Operation,
)
from daubed.ops.palette_space import apply_rgb_transform, refuse_indexed_selection, unchanged
from daubed.ops.rgba_space import apply_rgba_transform, rgba_region

DESCRIPTION = "Gradient Map"

SOURCE_STOPS = "stops"
SOURCE_PALETTE = "palette"

ALPHA_GRADIENT = ALPHA_FROM_GRADIENT

CHANNEL_LABELS = dict(
    zip(
        CHANNELS,
        (
            "Luminosity",
            "Red",
            "Green",
            "Blue",
            "Alpha",
            "Cyan",
            "Magenta",
            "Yellow",
            "Key (black)",
            "Hue",
            "Saturation",
            "Value",
        ),
    )
)

PALETTE_ON_TRUECOLOUR_REASON = (
    "A truecolour image has no palette to take a range from. Use the "
    "gradient stops instead."
)
ALPHA_CHANNEL_ON_INDEXED_REASON = (
    "An indexed image's transparency is its transparent index, so there is "
    "no alpha to map by."
)
GRADIENT_ALPHA_ON_INDEXED_REASON = (
    "Taking or multiplying by the gradient's alpha in an indexed palette would "
    "make colours transparent by their place on the ramp. Convert to truecolour first."
)
DITHER_ON_INDEXED_REASON = (
    "Dithering varies by where a pixel is, and an indexed image is recoloured "
    "through its palette, one colour per entry. Convert to truecolour first."
)

#: The palette verb's label where there is no palette to name entries of.
PALETTE_SOURCE_LABEL = "Stops from Palette Range"

#: `stops_histogram`'s entries in the dialog's cache, one per channel.
HISTOGRAM_CACHE_KEY = "gradient_map.position_counts"


def _translucent(stops) -> bool:
    return any(len(stop[1]) > 3 and stop[1][3] < 255 for stop in stops)


class GradientMapOperation(Operation):
    name = "gradient_map"
    writes = WRITES_PALETTE_ON_INDEXED
    title = "Gradient Map..."
    help_page = "09-changing-the-whole-image"
    menu = MENU_ADJUSTMENTS
    category = CATEGORY_COLOUR
    icon = "adjust-gradient-map"
    presets = True
    pointwise_window = True
    # Reverse sits under Blend, and the range on a tab of its own, for the
    # dialog's height, not their meaning.
    dialog_sections = (
        ("Blend", ("interpolation", "smooth", "steps", "step_count", "reverse")),
        ("Position", ("black", "white", "offset", "wrap", "repeat", "mirror")),
        ("Output", ("alpha", "mix")),
        ("Palette range", ("first", "last")),
    )
    status_tip = (
        "Map each colour's brightness, or another channel, onto a colour "
        "ramp, smooth or in flat or dithered bands, recolouring the palette "
        "on an indexed image."
    )

    def options_schema(self):
        return (
            ChoiceOption(
                name="channel",
                label="Map by",
                choices=tuple(CHANNEL_LABELS.items()),
                default=CHANNEL_LUMA,
                tip="Which channel of each colour picks its place on the ramp.",
            ),
            ChoiceOption(
                name="source",
                label="Ramp from",
                choices=((SOURCE_STOPS, "Gradient stops"), (SOURCE_PALETTE, "Palette range")),
                default=SOURCE_STOPS,
                tip="Where the colour ramp comes from.",
            ),
            GradientOption(
                name="gradient",
                label="Gradient",
                default=BLACK_TO_WHITE,
                tip=(
                    "Click the bar to add a stop, drag a stop to move it, "
                    "right-click or press Delete to remove it. Drag a "
                    "diamond to move where two stops blend half and half, "
                    "or right-click it to reset it. Focused, digits and +/- "
                    "select a stop, Up and Down change its opacity. A stop's "
                    "colour may be partly transparent; the image takes that "
                    "alpha only when Alpha uses the gradient's (truecolour)."
                ),
                alpha=True,
                midpoints=True,
            ),
            IndexOption(
                name="first",
                label="First entry",
                minimum=0,
                maximum=255,
                default=0,
                tip="The palette entry the darkest colours map to.",
            ),
            IndexOption(
                name="last",
                label="Last entry",
                minimum=0,
                maximum=255,
                default=255,
                tip="The palette entry the lightest colours map to.",
            ),
            BoolOption(
                name="reverse",
                label="Reverse",
                default=False,
                tip="Run the ramp the other way, so dark maps to its end.",
            ),
            ChoiceOption(
                name="interpolation",
                label="Blending",
                choices=(
                    (INTERP_SRGB, "sRGB"),
                    (INTERP_LINEAR, "Linear light"),
                    (INTERP_OKLAB, "OKLab (perceptual)"),
                    (INTERP_HUE_SHORT, "Hue, short way"),
                    (INTERP_HUE_LONG, "Hue, long way"),
                ),
                default=INTERP_SRGB,
                tip=(
                    "How colours blend between stops: Linear light is how "
                    "Paint.NET's Gradient Mapping blends, OKLab looks evenly "
                    "spaced, and the hue blends sweep round the colour wheel."
                ),
            ),
            IntOption(
                name="offset",
                label="Offset",
                minimum=-255,
                maximum=255,
                default=0,
                tip="Slide every colour's place along the ramp by this many steps.",
                slider=True,
            ),
            BoolOption(
                name="wrap",
                label="Wrap",
                default=True,
                tip=(
                    "Continue from the other end of the ramp when Offset "
                    "pushes a colour past one end, instead of holding there."
                ),
            ),
            ChoiceOption(
                name="alpha",
                label="Alpha",
                choices=(
                    (ALPHA_KEEP, "Keep the image's"),
                    (ALPHA_GRADIENT, "Take the gradient's"),
                    (ALPHA_MULTIPLY, "Multiply by the gradient's"),
                ),
                default=ALPHA_KEEP,
                tip=(
                    "Keep each pixel's own transparency, replace it with the "
                    "gradient's alpha at that place, or multiply the two. "
                    "Truecolour only."
                ),
            ),
            BoolOption(
                name="smooth",
                label="Smooth",
                default=False,
                tip="Curve smoothly through the stops instead of running straight between them.",
            ),
            ChoiceOption(
                name="steps",
                label="Steps",
                choices=(
                    (STEPS_OFF, "Off"),
                    (STEPS_FLAT, "Flat bands"),
                    (STEPS_DITHER, "Dithered bands"),
                ),
                default=STEPS_OFF,
                tip=(
                    "Cut the ramp into flat bands, or bands dithered into "
                    "each other on a truecolour image."
                ),
            ),
            IntOption(
                name="step_count",
                label="Step count",
                minimum=LEVELS_RANGE[0],
                maximum=LEVELS_RANGE[1],
                default=4,
                tip="How many bands the ramp is cut into, the same idea as Posterize's levels.",
                slider=True,
            ),
            IntOption(
                name="black",
                label="Black point",
                minimum=0,
                maximum=254,
                default=0,
                tip="Colours at or below this place take the start of the ramp.",
                slider=True,
            ),
            IntOption(
                name="white",
                label="White point",
                minimum=1,
                maximum=255,
                default=255,
                tip="Colours at or above this place take the end of the ramp.",
                slider=True,
            ),
            IntOption(
                name="repeat",
                label="Repeat",
                minimum=REPEAT_RANGE[0],
                maximum=REPEAT_RANGE[1],
                default=1,
                tip="Run the ramp this many times across the image's range, for stripes.",
                slider=True,
            ),
            BoolOption(
                name="mirror",
                label="Mirror",
                default=False,
                tip="Run every other copy of the ramp backwards, so the copies meet smoothly.",
            ),
            IntOption(
                name="mix",
                label="Mix",
                minimum=0,
                maximum=100,
                default=100,
                suffix=" %",
                tip="How much of the effect replaces the original colours.",
                slider=True,
            ),
        )

    def availability(self, document) -> Availability:
        return refuse_indexed_selection(document)

    def _effective(self, values: dict[str, Any], document) -> dict:
        """Every value filled through its option's `clamp`, then coerced to
        the document when one is given, and Smooth to the blend and stops.

        Document coercions also appear in `option_state`, since the dialog
        keeps the stored preference behind a displayed placeholder. Smooth
        stays editable and is coerced only here.
        """
        effective = {
            option.name: option.clamp(values.get(option.name, option.default))
            for option in self.options_schema()
        }
        if document is not None:
            palette = document.palette
            if palette is None:
                effective["source"] = SOURCE_STOPS
            else:
                top = len(palette) - 1
                effective["first"] = min(effective["first"], top)
                effective["last"] = min(effective["last"], top)
                if effective["channel"] == CHANNEL_ALPHA:
                    effective["channel"] = CHANNEL_LUMA
                effective["alpha"] = ALPHA_KEEP
                if effective["steps"] == STEPS_DITHER:
                    effective["steps"] = STEPS_FLAT
        if not self._smooth_runs(effective):
            effective["smooth"] = False
        return effective

    def _active_effective(self, values: dict[str, Any], document) -> dict:
        """The effective values a run on the active layer uses, which is what
        the preview and the stops histogram show."""
        return self._effective(values, document)

    @staticmethod
    def _smooth_runs(effective: dict) -> bool:
        """Whether Smooth can run. A palette range's stops are always opaque."""
        return effective["interpolation"] not in HUE_INTERPOLATIONS and (
            effective["source"] == SOURCE_PALETTE or not _translucent(effective["gradient"])
        )

    def option_state(self, name: str, document=None) -> OptionState:
        """Palette range refused on truecolour; alpha as a channel, alpha
        from the gradient and dithered steps refused on indexed. The range
        greys on truecolour and shows palette-clamped values on indexed."""
        value = self.option(name)
        effective = self._effective(self.options, document)
        indexed = document is not None and document.palette is not None
        if name == "source":
            if document is not None and document.palette is None:
                return OptionState(
                    True,
                    effective["source"],
                    disabled_choices=((SOURCE_PALETTE, PALETTE_ON_TRUECOLOUR_REASON),),
                )
            return OptionState(True, value)
        if name == "channel" and indexed:
            return OptionState(
                True,
                effective["channel"],
                disabled_choices=((CHANNEL_ALPHA, ALPHA_CHANNEL_ON_INDEXED_REASON),),
            )
        if name == "alpha" and indexed:
            return OptionState(
                True,
                effective["alpha"],
                disabled_choices=(
                    (ALPHA_GRADIENT, GRADIENT_ALPHA_ON_INDEXED_REASON),
                    (ALPHA_MULTIPLY, GRADIENT_ALPHA_ON_INDEXED_REASON),
                ),
            )
        if name == "steps" and indexed:
            return OptionState(
                True,
                effective["steps"],
                disabled_choices=((STEPS_DITHER, DITHER_ON_INDEXED_REASON),),
            )
        if name in ("first", "last"):
            shown = effective[name]
            if document is not None and document.palette is None:
                return OptionState(False, shown, reason=PALETTE_ON_TRUECOLOUR_REASON)
            return OptionState(True, shown)
        return OptionState(True, value)

    def _stops(self, effective: dict, document):
        if effective["source"] == SOURCE_PALETTE:
            return palette_ramp_stops(document.palette, effective["first"], effective["last"])
        return effective["gradient"]

    def _table(self, effective: dict, document):
        return build_ramp_rgba(
            self._stops(effective, document),
            reverse=effective["reverse"],
            interpolation=effective["interpolation"],
            smooth=effective["smooth"],
        )

    def table(self, values: dict[str, Any], document):
        """The `(256, 4)` gradient these values describe on `document`, before
        the input range, Offset, Repeat and Steps place the image on it."""
        return self._table(self._effective(values, document), document)

    def ramp(self, values: dict[str, Any], document):
        """The `(256, 3)` colour part of `table`."""
        return self.table(values, document)[:, :3].copy()

    @staticmethod
    def _placement(effective: dict) -> Placement:
        return Placement(
            black=effective["black"],
            white=effective["white"],
            offset=effective["offset"],
            wrap=effective["wrap"],
            repeat=effective["repeat"],
            mirror=effective["mirror"],
        )

    def _lookup(self, effective: dict, document) -> GradientLookup:
        return gradient_lookup(
            self._stops(effective, document),
            interpolation=effective["interpolation"],
            smooth=effective["smooth"],
            reverse=effective["reverse"],
            placement=self._placement(effective),
            steps=effective["steps"],
            step_count=effective["step_count"],
        )

    def lookup(self, values: dict[str, Any], document) -> GradientLookup:
        """The whole position chain these values describe, folded into tables."""
        return self._lookup(self._effective(values, document), document)

    def stops_drawing(self, name: str, values: dict[str, Any], document) -> RampDrawing | None:
        """`Operation.stops_drawing`, from the effective values, so an indexed
        image's coerced Keep still draws opaque. Dithered steps draw flat."""
        if name != "gradient":
            return None
        effective = self._effective(values, document)
        return RampDrawing(
            interpolation=effective["interpolation"],
            smooth=effective["smooth"],
            steps=0 if effective["steps"] == STEPS_OFF else effective["step_count"],
            show_alpha=effective["alpha"] in (ALPHA_GRADIENT, ALPHA_MULTIPLY),
        )

    def preset_swatch(self, values: dict[str, Any]):
        """`Operation.preset_swatch`: the stops a preset holds, drawn as the
        bar would draw them with every key it lacks at its default. None for
        a preset without stops, and for one on a palette range, whose ramp is
        the image's and whose stored stops go unused."""
        if "gradient" not in values or values.get("source") == SOURCE_PALETTE:
            return None
        drawing = self.stops_drawing("gradient", values, None)
        ramp = drawn_ramp(self._effective(values, None)["gradient"], drawing)
        if not drawing.show_alpha:
            ramp[:, 3] = 255
        return ramp

    def stops_sources(self, name: str, values: dict[str, Any], document) -> tuple:
        """`Operation.stops_sources`: the effective palette range as stops,
        greyed with a reason on truecolour. Named by the range it would copy,
        so the label follows First and Last."""
        if name != "gradient" or document is None:
            return ()
        if document.palette is None:
            return (StopsSource(PALETTE_SOURCE_LABEL, None, PALETTE_ON_TRUECOLOUR_REASON),)
        effective = self._effective(values, document)
        first, last = effective["first"], effective["last"]
        return (
            StopsSource(
                f"Stops from Palette Entries {first} to {last}",
                palette_ramp_stops(document.palette, first, last),
            ),
        )

    def stops_histogram(self, name: str, values: dict[str, Any], document, cache: dict):
        """`Operation.stops_histogram`: the samples counted along the
        effective channel with `channel_position` itself, once per channel
        into `cache`, then re-placed on every edit by the input range,
        Offset, Repeat and Reverse (before Steps, which the bar draws).
        The samples are the active layer's under the selection on
        truecolour, a random `PLOT_SAMPLES` of them on a large image, and
        the palette entries in use on indexed."""
        if name != "gradient" or document is None:
            return None
        effective = self._active_effective(values, document)
        channel = effective["channel"]
        key = (HISTOGRAM_CACHE_KEY, channel)
        counts = cache.get(key)
        if counts is None:
            # Read off the module, so a test's spy on it sees every count.
            counts = histogram.position_histogram(
                document,
                partial(channel_position, channel=channel),
                limit=histogram.PLOT_SAMPLES,
            )
            cache[key] = counts
        return landing_histogram(counts, self._placement(effective), effective["reverse"])

    @staticmethod
    def _needs_window(effective: dict, document) -> bool:
        """Whether this run reads alpha, writes it, or needs each pixel's
        place, which only a truecolour document can (`_effective` has
        already coerced an indexed one's values away from all three)."""
        return document is not None and document.palette is None and (
            effective["channel"] == CHANNEL_ALPHA
            or effective["alpha"] != ALPHA_KEEP
            or effective["steps"] == STEPS_DITHER
        )

    def _window_transform(self, effective: dict, document):
        """`(transform, placed)` for the window path."""
        placed = effective["steps"] == STEPS_DITHER
        build = dithered_rgba_transform if placed else lookup_rgba_transform
        lookup = self._lookup(effective, document)
        return build(lookup, effective["channel"], effective["alpha"], effective["mix"]), placed

    def preview_transform(self, values: dict[str, Any], document):
        """The colour-only transform `apply` runs, `unchanged` itself at Mix
        0, or None on the window path, which previews through
        `preview_window` instead."""
        effective = self._effective(values, document)
        if effective["mix"] == 0:
            return unchanged
        # A dither needs a document to place its pixels in.
        if self._needs_window(effective, document) or effective["steps"] == STEPS_DITHER:
            return None
        return lookup_rgb_transform(
            self._lookup(effective, document), effective["channel"], effective["mix"]
        )

    def preview_window(self, values: dict[str, Any], document):
        """The region `apply` writes, on the window path, else None (Mix 0
        included). Exactly one of this and `preview_transform` answers."""
        effective = self._active_effective(values, document)
        if effective["mix"] == 0 or not self._needs_window(effective, document):
            return None
        transform, placed = self._window_transform(effective, document)
        region = rgba_region(transform, document.selection, placed=placed)
        return partial(region, document.layers[document.active_index].pixels)

    def apply(self, document, values) -> bool:
        effective = self._effective(values, document)
        if effective["mix"] == 0:
            return False
        if self._needs_window(effective, document):
            transform, placed = self._window_transform(effective, document)
            return apply_rgba_transform(
                document, transform, description=DESCRIPTION, placed=placed
            )
        transform = self.preview_transform(values, document)
        return apply_rgb_transform(document, transform, description=DESCRIPTION)


__all__ = [
    "ALPHA_CHANNEL_ON_INDEXED_REASON",
    "DITHER_ON_INDEXED_REASON",
    "GRADIENT_ALPHA_ON_INDEXED_REASON",
    "GradientMapOperation",
    "PALETTE_ON_TRUECOLOUR_REASON",
    "PALETTE_SOURCE_LABEL",
]
