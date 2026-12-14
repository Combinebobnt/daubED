"""Adjustable-option schema and the mixin that holds a set of values.

**Here rather than in `daubed/tools/` because an option is not a tool idea.**
The schema is plain data describing a number or a fixed choice, and the mixin
below is the tiny amount of behaviour that goes with holding one value per
declared option. Nothing in either knows what a pointer event is, so anything
the program gains later that takes user-adjustable parameters can hold them the
same way without dragging `on_press`, `is_live` and `adopt_selection` into its
namespace.

`daubed/tools/base.py` re-exports every name here, so a tool module importing
`IntOption` from where it always did still gets *this* class. That matters more
than tidiness: a second copy of `IntOption` would compare unequal to the first
and every `isinstance` in the options strip would start answering the wrong
question, silently. A test pins the identity for that reason.

**Qt-free, like the rest of `core/`**, and enforced by the headless-import
guard rather than left to this sentence.

`IndexOption` is structurally identical to `IntOption`, minus a unit suffix
that a palette index has no use for: it is its own type only so a widget
layer can render it as a palette-index picker rather than a plain number, and
so a declared colour pair can tell "this is a palette index" from "this is
any other integer" by type alone.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from daubed.core.icon_names import ICON_NAMES

#: The gradient bars a slider-bearing option may ask for. A name here is a
#: contract with `ui/gradient_bars.py`, which has one ramp per entry; a test
#: pins the two sets equal, since a name with no ramp behind it renders as a
#: plain groove and reads as the flag not working.
GRADIENT_NAMES = (
    "hue-delta",
    "saturation-delta",
    "lightness-delta",
    "midtones-delta",
    "brightness-delta",
    "contrast-delta",
    # Colorize's knobs are absolute rather than signed deltas, so a
    # delta ramp would picture the wrong sweep for them.
    "hue-absolute",
    "saturation-absolute",
    # Color Balance's three axes, Tint's amount, Sepia's intensity and
    # Outline's Darken by, each swept through its own operation.
    "color-balance-cyan-red",
    "color-balance-magenta-green",
    "color-balance-yellow-blue",
    "tint-amount",
    "sepia-intensity",
    "darken",
)

#: The widest range that earns a slider: sizes up to 4096 px (cells,
#: wavelengths, shifts) take one, canvas offsets (spans of 65535 and up) stay
#: number boxes. Seeds take one whatever their span.
SLIDER_MAX_SPAN = 4096

#: The most QSlider ticks a float slider may need, one per `decimals` step.
FLOAT_SLIDER_MAX_TICKS = 1_000_000


@dataclass(frozen=True)
class IntOption:
    """One whole-number option, as data a widget layer can render.

    Data rather than a widget, because this package is Qt-free and a test
    enforces it. The options strip is the only thing in the program that knows
    what a spin box is, so an option holder can be driven and asserted on
    without a QApplication.

    `unbuilt_reason` marks an option that is declared but refuses. It is the
    same seam the closest-match conversion and the `grAb` flip convention use:
    visible, named, and raising, so nobody quietly picks a convention that
    would be wrong to pick.

    `slider` opts a bounded, small-range option into a slider beside its spin
    box, on a surface that passes `field_for_option`'s `allow_slider` gate.
    `gradient`, only meaningful alongside `slider=True`, names one of
    `GRADIENT_NAMES` for the groove to paint. Which options *should* carry a
    slider is `slider_expected`'s rule: a bounded range no wider than
    `SLIDER_MAX_SPAN`, or any random seed. Every effect and selection-command
    field is held to it by `tests/test_slider_rule.py`, which names each
    exemption with its reason. The flag itself still defaults off rather than
    being computed, because tool options share this type and the options strip
    is width-budgeted: a computed default would sprout a slider beside every
    brush size.

    `group` gathers options the options strip shows as one: the first option
    of a group renders in the strip as itself, and the rest of the group sit
    in a popup behind a small button beside it. Every other surface ignores
    it and renders the options flat. Plain data, so this stays Qt-free.

    `randomize_on_open` marks a random seed: the generated parameter dialog
    draws a fresh value (`fresh_value`) each time it opens, and every other
    caller (a script, a macro, a preset, the stored diff) sees `default`.
    """

    name: str
    label: str
    minimum: int
    maximum: int
    default: int
    tip: str = ""
    suffix: str = ""
    unbuilt_reason: str = ""
    slider: bool = False
    gradient: str = ""
    group: str = ""
    randomize_on_open: bool = False

    def __post_init__(self) -> None:
        """Raise rather than fall back, matching `unbuilt_reason`'s own
        treatment: the built-in schemas are constructed at import time, so a
        typo here can never reach a user at all."""
        if self.gradient and not self.slider:
            raise ValueError(
                f"{self.name!r} declares gradient={self.gradient!r} without slider=True"
            )
        if self.gradient and self.gradient not in GRADIENT_NAMES:
            raise ValueError(f"{self.name!r} declares an unknown gradient {self.gradient!r}")

    @property
    def is_built(self) -> bool:
        return not self.unbuilt_reason

    def clamp(self, value: int) -> int:
        return max(self.minimum, min(self.maximum, int(value)))


def fresh_value(option: IntOption, current, rng) -> int:
    """A value drawn uniformly from `option`'s range, other than `current`.

    `current` is excluded only when it is in range and the range holds more
    than one value, so "fresh" is literally true against the remembered seed
    without relying on two draws not colliding. `rng` is anything with
    `randrange` (a `random.Random`); this module keeps no RNG of its own.
    """
    low, high = option.minimum, option.maximum
    if high <= low or not isinstance(current, int) or not low <= current <= high:
        return rng.randrange(low, high + 1)
    drawn = rng.randrange(low, high)
    return drawn + 1 if drawn >= current else drawn


@dataclass(frozen=True)
class FloatOption:
    """One fractional-number option, as data a widget layer can render.

    `IntOption`'s sibling, sharing its field names and its coercion method
    name so `OptionHolder.set_option` still needs no type dispatch. It exists
    because a gamma of 1.0 is a real number, and the alternative every editor
    that lacks this type reaches for, an integer in hundredths, puts the
    scaling in two places and gets it wrong in one of them eventually.

    **`decimals` is not cosmetic.** It is the grid the value is rounded to as
    well as the number of places shown, because a stored value off that grid
    would display as one number and apply as another.

    `slider` follows `IntOption`'s rule; the slider maps linearly onto one
    tick per `decimals` grid step, so a range needing more than
    `FLOAT_SLIDER_MAX_TICKS` ticks is refused. `gradient` exists for
    structural parity only and is refused: no float option has a ramp.

    `step` is how far one arrow, wheel notch or key press moves the value.
    Left unset it is one unit in the last decimal place. It changes nothing
    else: typing and `clamp` still land on the `decimals` grid, so a coarse
    step never makes the in-between values unreachable.
    """

    name: str
    label: str
    minimum: float
    maximum: float
    default: float
    decimals: int = 2
    tip: str = ""
    suffix: str = ""
    unbuilt_reason: str = ""
    slider: bool = False
    gradient: str = ""
    step: float | None = None

    def __post_init__(self) -> None:
        """Raise rather than fall back, for `IntOption.__post_init__`'s own
        reason: schemas are built at import time, so a typo cannot reach a
        user."""
        if self.gradient:
            raise ValueError(f"{self.name!r} asks for a gradient; no float gradient ramps exist")
        if self.slider and _float_ticks(self) > FLOAT_SLIDER_MAX_TICKS:
            raise ValueError(
                f"{self.name!r} asks for a slider over {_float_ticks(self)} grid steps, "
                f"more than {FLOAT_SLIDER_MAX_TICKS}"
            )
        # A step finer than the grid is rounded away by the spin box, so the
        # arrows would silently do nothing. The negated test also refuses NaN.
        if self.step is not None and not self.step >= 10**-self.decimals:
            raise ValueError(
                f"{self.name!r} declares step={self.step!r}, finer than its "
                f"{self.decimals}-decimal grid"
            )

    @property
    def is_built(self) -> bool:
        return not self.unbuilt_reason

    @property
    def single_step(self) -> float:
        """`step`, or one unit in the last decimal place when it is unset."""
        return 10**-self.decimals if self.step is None else self.step

    def clamp(self, value) -> float:
        return round(max(self.minimum, min(self.maximum, float(value))), self.decimals)


def _float_ticks(option: FloatOption) -> int:
    return round((option.maximum - option.minimum) * 10**option.decimals)


def slider_expected(option) -> bool:
    """Whether `option` should carry `slider=True` under the slider rule.

    A built `IntOption` or `FloatOption` whose span is at most
    `SLIDER_MAX_SPAN`, plus every random seed (named `seed`, or
    `randomize_on_open`) whatever its span: a seed's value means nothing, so
    a drag is the quick way to try another one. A float must also fit
    `FLOAT_SLIDER_MAX_TICKS`, so the rule never asks for a slider the schema
    would refuse. Anything else, `IndexOption` included, answers False.
    """
    if type(option) not in (IntOption, FloatOption) or not option.is_built:
        return False
    if option.name == "seed" or getattr(option, "randomize_on_open", False):
        return True
    if option.maximum - option.minimum > SLIDER_MAX_SPAN:
        return False
    return not isinstance(option, FloatOption) or _float_ticks(option) <= FLOAT_SLIDER_MAX_TICKS


@dataclass(frozen=True)
class ChoiceOption:
    """One option chosen from a fixed set, as data a widget layer can render.

    `IntOption`'s sibling, and shaped like it deliberately, including the
    name of its coercion method. `OptionHolder.set_option` calls
    `option.clamp(value)` without asking what kind of option it holds, so
    sharing the name is what keeps a type dispatch out of the protocol
    entirely.

    `choices` is `((value, label), ...)`: the value is what the holder stores
    and what reaches a settings file, the label is what the user reads. Two
    fields rather than one because a stored value must survive a relabelling.

    `icons` and `tips` are optional `(value, text)` pairs for those same
    values. Icons name entries in `ICON_NAMES`, not GUI objects.

    `group` is `IntOption.group`.
    """

    name: str
    label: str
    choices: tuple[tuple[str, str], ...]
    default: str
    tip: str = ""
    unbuilt_reason: str = ""
    group: str = ""
    icons: tuple[tuple[str, str], ...] = ()
    tips: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        if not (self.icons or self.tips):
            return
        values = {value for value, _label in self.choices}
        for field, pairs in (("icons", self.icons), ("tips", self.tips)):
            for value, text in pairs:
                if value not in values:
                    raise ValueError(f"{self.name!r} declares {field} for unknown choice {value!r}")
                if field == "icons" and text not in ICON_NAMES:
                    raise ValueError(f"{self.name!r} declares an unknown icon {text!r}")

    def icon_for(self, value: str) -> str:
        return next((icon for choice, icon in self.icons if choice == value), "")

    def tip_for(self, value: str) -> str:
        return next((tip for choice, tip in self.tips if choice == value), "")

    @property
    def is_built(self) -> bool:
        return not self.unbuilt_reason

    def clamp(self, value) -> str:
        """The value if this option offers it, the default otherwise.

        Falling back rather than raising, for the reason `clamp` exists at
        all: a settings file written by an older build is exactly what
        produces a value no longer on the list, and this program's settings
        layer degrades a broken config to defaults rather than refusing to
        start.
        """
        for choice, _label in self.choices:
            if choice == value:
                return choice
        return self.default


@dataclass(frozen=True)
class IndexOption:
    """One palette-index option: a whole number naming an entry in whichever
    palette the open document currently has.

    `IntOption`'s sibling in every field but one (no unit `suffix`, since an
    index has no unit to display), and this module's docstring says why it is
    a distinct type rather than a reuse of `IntOption` under a different
    label. The declared `minimum`/`maximum` are an author-chosen bound fixed
    at schema time; a document whose palette is shorter than that is
    `option_state`'s concern, not this dataclass's.

    `group` is `IntOption.group`.
    """

    name: str
    label: str
    minimum: int
    maximum: int
    default: int
    tip: str = ""
    unbuilt_reason: str = ""
    group: str = ""

    @property
    def is_built(self) -> bool:
        return not self.unbuilt_reason

    def clamp(self, value: int) -> int:
        return max(self.minimum, min(self.maximum, int(value)))


@dataclass(frozen=True)
class ColourOption:
    """One RGBA colour option, as data a widget layer can render.

    Stored the same way `tools.base.ToolContext` already carries a drawing
    colour: four 0..255 components in a plain tuple, so nothing here needs
    Qt's `QColor` to be understood. `IndexOption`'s truecolour counterpart: an
    operation that takes a colour meaning a palette index on an indexed
    document and an RGBA value on a truecolour one declares both, and
    `option_state` greys whichever does not apply to the open document.

    `group` is `IntOption.group`.
    """

    name: str
    label: str
    default: tuple[int, int, int, int]
    tip: str = ""
    unbuilt_reason: str = ""
    group: str = ""

    @property
    def is_built(self) -> bool:
        return not self.unbuilt_reason

    def clamp(self, value) -> tuple[int, int, int, int]:
        """The value coerced to four components clamped to 0..255, or the
        default if it cannot be read as one.

        Falls back rather than raising, matching `ChoiceOption.clamp`: a
        settings file written by an older build, or one hand-edited into the
        wrong shape, is exactly what produces a value this cannot use.
        """
        try:
            red, green, blue, alpha = value
            return (
                max(0, min(255, int(red))),
                max(0, min(255, int(green))),
                max(0, min(255, int(blue))),
                max(0, min(255, int(alpha))),
            )
        except (TypeError, ValueError):
            return self.default


@dataclass(frozen=True)
class CurveOption:
    """One tone curve set: a mode, an interpolation style, and the control
    points of every channel any mode offers.

    **One compound option rather than a mode combo, a style combo and four
    point sets side by side**, and that is the load-bearing shape decision.
    `OperationDialog` renders exactly one row per declared option and a field
    cannot observe a sibling's value, so the separate-options arrangement
    produces four stacked graph editors that cannot hide themselves, cannot
    know which mode is selected and cannot know which style to draw with. It
    is also the arrangement in which four shared curve slots get reinterpreted
    per mode, so the Red curve silently becomes the Cyan curve on a mode
    switch. Keying the points by channel *name* inside one value is what makes
    that last failure impossible to write.

    The widget owns the mode, style and channel controls and emits the whole
    dict, so `OperationDialog` needs no change for this type beyond the
    dispatch. A non-scalar option value has precedent: `ColourOption` already
    stores a four-tuple.

        {"mode": "rgb", "style": "spline",
         "channels": {"red": ((0, 0), (255, 255)), ...}}
    """

    name: str
    label: str
    default: dict
    tip: str = ""
    unbuilt_reason: str = ""

    @property
    def is_built(self) -> bool:
        return not self.unbuilt_reason

    def clamp(self, value) -> dict:
        """The value with every unusable part replaced from `default`, never
        raising, for `ColourOption.clamp`'s reason: a settings file written by
        an older build is exactly what produces one.

        **Part by part, not all or nothing**, which is where this departs
        from `ColourOption`. A colour is one atomic value with nothing to
        salvage, but the parts here are independent, and the realistic older
        build is one that had three modes rather than five: falling back
        wholesale would throw away the user's RGB curves because the CMYK
        channels are absent, which is a worse answer than filling those in.

        **Lists are canonicalised to tuples.** Every persistence layer that
        round-trips this value through JSON hands the points back as lists,
        so accepting them and storing tuples is the whole point rather than a
        nicety: without it the stored value differs from the schema default
        by type alone and compares unequal to it forever.
        """
        # Imported here rather than at module scope: `core/tone_curve.py`
        # reaches `core/palette_ops.py` and so the whole document model, and
        # this module is the one every tool imports its schema types from.
        from daubed.core.tone_curve import CHANNELS, IDENTITY, MODE_CHANNELS, STYLES

        default = self.default
        source = value if isinstance(value, dict) else {}
        mode = source.get("mode")
        if mode not in MODE_CHANNELS:
            mode = default.get("mode")
        style = source.get("style")
        if style not in STYLES:
            style = default.get("style")
        stored = source.get("channels")
        if not isinstance(stored, dict):
            stored = {}
        fallback = default.get("channels", {})
        channels = {}
        for channel in CHANNELS:
            points = _curve_points_or_none(stored.get(channel))
            if points is None:
                points = _curve_points_or_none(fallback.get(channel)) or IDENTITY
            channels[channel] = points
        return {"mode": mode, "style": style, "channels": channels}


def _curve_points_or_none(points):
    """`points` as a canonical tuple of int pairs, or None if it is not a
    usable curve. Validated before coercion, never after: `int(0.5)` would
    turn a value the shared rule refuses into one it accepts."""
    from daubed.core.tone_curve import validate_points

    if points is None or validate_points(points) is not None:
        return None
    return tuple((int(x), int(y)) for x, y in points)


#: How many stops a gradient holds. 256 lets any palette range become stops,
#: one per entry, and stops at every whole position reproduce any ramp exactly
#: where the default placement samples it. Defined here, not in
#: `core/gradient_map.py` (which re-exports both), so that `GradientOption`
#: can default to them without this module importing the document model.
MIN_STOPS = 2
MAX_STOPS = 256


@dataclass(frozen=True)
class GradientOption:
    """A colour ramp as a list of stops, `((position, (r, g, b)), ...)`.

    `core/gradient_map.py` owns what the stops mean and what counts as a
    valid list; this is the schema type a widget layer renders as a stops
    bar. `min_stops` and `max_stops` bound how many the editor lets the user
    hold, inside the `MIN_STOPS`..`MAX_STOPS` (2..256) the stop rules allow,
    and default to that whole range, so `clamp` and the editor follow the
    rules' own cap rather than a copy of it. `alpha` lets a stop carry a
    fourth, alpha channel, and `midpoints` a third element, its midpoint.

    How the editor draws the ramp (its blend, and whether its alpha shows) is
    the operation's `stops_drawing` hook, not a field here.
    """

    name: str
    label: str
    default: tuple
    tip: str = ""
    unbuilt_reason: str = ""
    min_stops: int = MIN_STOPS
    max_stops: int = MAX_STOPS
    alpha: bool = False
    midpoints: bool = False

    @property
    def is_built(self) -> bool:
        return not self.unbuilt_reason

    def clamp(self, value) -> tuple:
        """The value as sorted stop tuples, or `default` as a whole if it is
        not a usable stop list or holds the wrong number of stops.

        **All or nothing**, unlike `CurveOption.clamp`: a curve's channels are
        independent parts worth salvaging, but a stop list with one bad stop
        has no meaningful remainder. Lists are canonicalised to tuples for
        that method's reason, so a JSON round trip compares equal.
        """
        # Imported here for `CurveOption.clamp`'s reason.
        from daubed.core.gradient_map import canonical_stops, validate_stops

        if validate_stops(value, alpha=self.alpha, midpoints=self.midpoints) is not None or not (
            self.min_stops <= len(value) <= self.max_stops
        ):
            return self.default
        return canonical_stops(value)


#: How many entries each half of a `PoolOption` holds, and a weight's range.
MIN_POOL_ENTRIES = 1
MAX_POOL_ENTRIES = 64
POOL_WEIGHT_RANGE = (1, 100)

#: The two halves of a pool value, in the order a reader names them.
POOL_HALVES = ("indices", "colours")


def _is_whole(value) -> bool:
    """A real int, never a bool or a float that happens to be whole."""
    return isinstance(value, int) and not isinstance(value, bool)


MAX_RGB_LIST_ENTRIES = 256


def validate_rgb_list(value) -> str | None:
    """Why `value` is not an ordered list of RGB bytes, or None."""
    if not isinstance(value, (list, tuple)):
        return "it is not a list of RGB colours"
    if len(value) > MAX_RGB_LIST_ENTRIES:
        return f"it holds {len(value)} colours; at most {MAX_RGB_LIST_ENTRIES} are allowed"
    for number, colour in enumerate(value, start=1):
        if (
            not isinstance(colour, (list, tuple))
            or len(colour) != 3
            or not all(_is_whole(c) and 0 <= c <= 255 for c in colour)
        ):
            return f"colour {number} is not three whole numbers from 0 to 255"
    return None


@dataclass(frozen=True)
class RgbListOption:
    """An imported palette's ordered RGB triples, or `()` when unloaded.

    A custom dialog supplies the editor. Order matters for nearest-colour ties;
    neither sorting nor repairing an entry is a safe coercion. Accept the
    equivalent JSON lists and store only tuples of byte-valued ints.
    """

    name: str
    label: str
    default: tuple[tuple[int, int, int], ...] = ()
    tip: str = ""
    unbuilt_reason: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "default", self.clamp(self.default))

    @property
    def is_built(self) -> bool:
        return not self.unbuilt_reason

    def clamp(self, value) -> tuple[tuple[int, int, int], ...]:
        problem = validate_rgb_list(value)
        if problem is not None:
            raise ValueError(problem)
        return tuple((int(r), int(g), int(b)) for r, g, b in value)


#: The largest variance a byte channel can have, 127.5 squared, rounded up.
COLOUR_STATS_COV_LIMIT = 16257.0
COLOUR_STATS_DECIMALS = 4
COLOUR_STATS_LENGTH = 9


def validate_colour_stats(value) -> str | None:
    """Why `value` is not stored colour statistics, or None: `()`, or nine
    finite numbers, a mean red, green, blue (0 to 255) then covariance
    rr, rg, rb, gg, gb, bb (each within plus or minus 16257)."""
    if not isinstance(value, (list, tuple)):
        return "it is not a list of numbers"
    if len(value) == 0:
        return None
    if len(value) != COLOUR_STATS_LENGTH:
        return f"it holds {len(value)} numbers where {COLOUR_STATS_LENGTH} are needed"
    for number, entry in enumerate(value, start=1):
        if (
            isinstance(entry, bool)
            or not isinstance(entry, (int, float))
            or not math.isfinite(entry)
        ):
            return f"number {number} is not a finite number"
        low, high = (
            (0.0, 255.0) if number <= 3 else (-COLOUR_STATS_COV_LIMIT, COLOUR_STATS_COV_LIMIT)
        )
        if not low <= entry <= high:
            return f"number {number} is outside {low:g} to {high:g}"
    return None


@dataclass(frozen=True)
class ColourStatsOption:
    """A reference image's colour statistics, or `()` when none is stored.

    `RgbListOption`'s sibling: a custom dialog supplies the editor, by
    measuring a source image. The value is a mean and a symmetric covariance
    in nine numbers (`validate_colour_stats`), each rounded to four decimals
    here so the stored value, the preview and Apply all read the same
    numbers. A malformed value is refused, never repaired.
    """

    name: str
    label: str
    default: tuple[float, ...] = ()
    tip: str = ""
    unbuilt_reason: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "default", self.clamp(self.default))

    @property
    def is_built(self) -> bool:
        return not self.unbuilt_reason

    def clamp(self, value) -> tuple[float, ...]:
        problem = validate_colour_stats(value)
        if problem is not None:
            raise ValueError(problem)
        return tuple(round(float(entry), COLOUR_STATS_DECIMALS) + 0.0 for entry in value)


#: The longest text a `TextOption` holds unless it says otherwise.
TEXT_MAX_LENGTH = 4096


@dataclass(frozen=True)
class TextOption:
    """Free text, such as a ZDoom translation string.

    A custom dialog supplies the editor. **Over-long text is refused, never
    cut**: a truncated translation can still parse, into a different table
    than the one written, so a shortened value is worse than none.
    """

    name: str
    label: str
    default: str = ""
    max_length: int = TEXT_MAX_LENGTH
    tip: str = ""
    unbuilt_reason: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "default", self.clamp(self.default))

    @property
    def is_built(self) -> bool:
        return not self.unbuilt_reason

    def clamp(self, value) -> str:
        if not isinstance(value, str):
            raise ValueError("it is not text")
        if len(value) > self.max_length:
            raise ValueError(
                f"it is {len(value)} characters; at most {self.max_length} are allowed"
            )
        return value


#: How many indices a `RemapOption` holds: one target per palette index.
REMAP_LENGTH = 256


def validate_remap(value) -> str | None:
    """Why `value` is not 256 palette indices, or None."""
    if not isinstance(value, (list, tuple)):
        return "it is not a list of palette indices"
    if len(value) != REMAP_LENGTH:
        return f"it holds {len(value)} indices where {REMAP_LENGTH} are needed"
    for number, entry in enumerate(value):
        if not _is_whole(entry) or not 0 <= entry <= 255:
            return f"entry {number} is not an index from 0 to 255"
    return None


@dataclass(frozen=True)
class RemapOption:
    """An index-to-index table, `uint8[256]` as 256 plain ints: entry `i` is
    the index that `i` becomes.

    `RgbListOption`'s sibling: a custom dialog supplies the editor, and a
    malformed value is refused, never repaired, since a padded or clipped
    table moves pixels nobody asked to move. The default is the identity.
    """

    name: str
    label: str
    default: tuple[int, ...] = tuple(range(REMAP_LENGTH))
    tip: str = ""
    unbuilt_reason: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "default", self.clamp(self.default))

    @property
    def is_built(self) -> bool:
        return not self.unbuilt_reason

    def clamp(self, value) -> tuple[int, ...]:
        problem = validate_remap(value)
        if problem is not None:
            raise ValueError(problem)
        return tuple(int(entry) for entry in value)


def _pool_half_problem(half: str, entries) -> str | None:
    """Why `entries` is not a usable `half` of a pool, or None."""
    if not isinstance(entries, (list, tuple)):
        return f"its {half} are not a list"
    if not MIN_POOL_ENTRIES <= len(entries) <= MAX_POOL_ENTRIES:
        return (
            f"it holds {len(entries)} {half}, where {MIN_POOL_ENTRIES} to "
            f"{MAX_POOL_ENTRIES} are allowed"
        )
    low, high = POOL_WEIGHT_RANGE
    for number, entry in enumerate(entries, start=1):
        where = f"{half} entry {number}"
        if not isinstance(entry, (list, tuple)) or len(entry) != 2:
            return f"{where} is not a value and a weight"
        value, weight = entry
        if half == "indices":
            if not _is_whole(value) or not 0 <= value <= 255:
                return f"{where} is not an index from 0 to 255"
        elif (
            not isinstance(value, (list, tuple))
            or len(value) != 3
            or not all(_is_whole(c) and 0 <= c <= 255 for c in value)
        ):
            return f"{where} is not three whole numbers from 0 to 255"
        if not _is_whole(weight) or not low <= weight <= high:
            return f"{where} has a weight that is not a whole number from {low} to {high}"
    return None


def validate_pool(value) -> str | None:
    """Why `value` is not a usable pool, or None: the one definition of
    valid, shared by `PoolOption.clamp` and macro and preset resolution."""
    if not isinstance(value, dict):
        return "it is not a pair of index and colour lists"
    for half in POOL_HALVES:
        if half not in value:
            return f"it has no {half}"
        problem = _pool_half_problem(half, value[half])
        if problem is not None:
            return problem
    return None


def _canonical_half(half: str, entries) -> tuple:
    if half == "indices":
        return tuple((int(v), int(w)) for v, w in entries)
    return tuple(((int(v[0]), int(v[1]), int(v[2])), int(w)) for v, w in entries)


@dataclass(frozen=True)
class PoolOption:
    """A weighted pool of values to pick from: palette indices for an indexed
    document, RGB colours for a truecolour one, both held in one value.

        {"indices": ((index, weight), ...),
         "colours": (((r, g, b), weight), ...)}

    **Both halves in one option**, `CurveOption`'s shape: the editor shows
    only the half the open document can use, and a preset or macro step saved
    on one kind of image still means something on the other.
    """

    name: str
    label: str
    default: dict
    tip: str = ""
    unbuilt_reason: str = ""

    @property
    def is_built(self) -> bool:
        return not self.unbuilt_reason

    def clamp(self, value) -> dict:
        """The value with an unusable half replaced from `default`, never
        raising. **Part by part**, for `CurveOption.clamp`'s reason, and lists
        are canonicalised to tuples so a JSON round trip compares equal."""
        source = value if isinstance(value, dict) else {}
        result = {}
        for half in POOL_HALVES:
            entries = source.get(half)
            if _pool_half_problem(half, entries) is not None:
                entries = self.default[half]
            result[half] = _canonical_half(half, entries)
        return result


@dataclass(frozen=True)
class BoolOption:
    """One on/off option, as data a widget layer can render as a checkbox.

    A distinct type rather than a two-choice `ChoiceOption`: a flag reads
    better as a checkbox than as a combo box offering exactly two rows, and
    the dispatch that renders these already branches on type, so one more
    branch costs nothing further once it branches at all.

    `group` is `IntOption.group`.
    """

    name: str
    label: str
    default: bool
    tip: str = ""
    unbuilt_reason: str = ""
    group: str = ""

    @property
    def is_built(self) -> bool:
        return not self.unbuilt_reason

    def clamp(self, value) -> bool:
        return bool(value)


#: Any declared option. Named so a schema can hold all of them without every
#: annotation spelling the union out.
Option = (
    IntOption
    | FloatOption
    | ChoiceOption
    | IndexOption
    | ColourOption
    | BoolOption
    | CurveOption
    | GradientOption
    | PoolOption
    | RgbListOption
    | ColourStatsOption
    | TextOption
    | RemapOption
)


@dataclass(frozen=True)
class OptionState:
    """How one option should appear *right now*, given the open document.

    The counterpart to `unbuilt_reason`, and deliberately a separate mechanism.
    That one is static: an option with a reason is unbuilt whatever is open,
    which is why the strip's set of disabled fields can be asserted as an exact
    equality. This one is dynamic, since the Brush's edge is forced to Stipple
    on an indexed document and free on a truecolour one, so it is a question
    asked per document rather than a fact about the schema.

    **`value` is the display value, not the stored one, and that is the
    load-bearing part.** A strip that greyed a control while still showing the
    stored value would be a widget that lies: the paint path would be stippling
    while the combo read Smooth, and nothing would raise. Every display path
    goes through here for that reason.

    That holds for a *greyed* control. A live one shows the stored value even
    where the paint path ignores it (Anti-alias on a Square tip): no builtin
    holder greys an option because another option's value makes it do nothing,
    only because the document refuses it or the tool fixes it (the Pencil's
    Size), so a user can set it up before it applies. An addon operation may
    still grey by value.
    """

    enabled: bool
    value: Any
    reason: str = ""

    #: `((choice, reason), ...)`: individual choices *within* an option that
    #: this document refuses, while the option as a whole stays usable.
    #:
    #: A third state rather than a wider reading of `enabled`, because
    #: "greyed" and "greyed except for one entry on its list" are genuinely
    #: different answers, and Curves needs the second: its Alpha mode rewrites
    #: what an indexed palette's alpha column means, which is tRNS, while its
    #: other four modes are fine there. Greying the whole option instead would
    #: take away RGB, Luminosity, HSV and CMYK on every indexed document.
    #: Generic rather than curve-shaped, so a `ChoiceOption` with one
    #: inapplicable row can say the same thing.
    disabled_choices: tuple[tuple[str, str], ...] = ()


class OptionHolder:
    """Holds one value per option its schema declares.

    Everything a class needs to own a set of adjustable parameters, and
    nothing else: no event handlers, no document, no lifecycle. `Tool` mixes
    it in, and so can anything later that takes parameters without being a
    tool.

    The error message from `set_option` names `self.name`, so a subclass is
    expected to carry one. The empty default keeps a bare `OptionHolder`
    usable in a test without making the attribute look optional to a real
    subclass.
    """

    #: Stable identifier of whatever is holding these options. Overridden by
    #: every real subclass; read here only to name the holder in an error.
    name = ""

    def __init__(self) -> None:
        """Seed every option from its schema default.

        A holder is usable the moment it is constructed, so the options strip
        is only ever a view over these values. A strip that had to push its own
        defaults in would be a second copy of them, and the two would disagree
        for whichever tool the user never selected.
        """
        self._options: dict[str, Any] = {
            option.name: option.default for option in self.options_schema()
        }

    def options_schema(self) -> tuple[Option, ...]:
        """The adjustable options, for the options strip to render."""
        return ()

    def find_option(self, name: str) -> Option | None:
        for option in self.options_schema():
            if option.name == name:
                return option
        return None

    @property
    def options(self) -> dict[str, Any]:
        """The current values, as plain data for persistence."""
        return dict(self._options)

    def option(self, name: str):
        return self._options[name]

    def option_state(self, name: str, document=None) -> OptionState:
        """How `name` should appear with `document` open.

        The default says "enabled, showing what is stored", which is every
        option of every tool that does not care what kind of document it is
        painting on. A holder whose option is constrained by the document
        overrides this and returns the *effective* value, so the control and
        the paint path cannot disagree. It must also answer with `document`
        None, applying only its value rules: Restore Defaults asks that way
        to tell a document-greyed field from a value-greyed one. Panel Shift
        uses this to grey out the controls for its inactive mode.
        """
        return OptionState(True, self.option(name))

    def option_state_at(self, name: str, values, document=None) -> OptionState:
        """`option_state` as it would answer if `values` were the stored ones.

        For a surface holding edits the holder has not been given yet, such as
        a dialog with a Cancel, so an option greyed by another option's value
        follows the edit rather than the last accepted value. Works for every
        override unchanged, since each reads through `option()`: the stored
        dict is swapped for the call and put back whatever it raises.
        """
        stored = self._options
        self._options = {**stored, **values}
        try:
            return self.option_state(name, document)
        finally:
            self._options = stored

    def set_option(self, name: str, value) -> None:
        """Store `value`, clamped into the option's range.

        **Usually clamped rather than refused.** A spin box cannot produce an
        out-of-range value, but a settings file written by an older build can,
        and this program's settings layer degrades a broken config to defaults
        rather than refusing to start. An RGB list, stored colour statistics,
        text and a remap table have no safe repair and refuse malformed
        entries.

        An option carrying an `unbuilt_reason` raises instead. Storing a value
        nothing reads would be worse than the refusal: the control would appear
        to work.
        """
        option = self.find_option(name)
        if option is None:
            raise KeyError(f"{self.name} has no option named {name!r}")
        if not option.is_built:
            raise NotImplementedError(option.unbuilt_reason)
        self._options[name] = option.clamp(value)


__all__ = [
    "BoolOption",
    "COLOUR_STATS_COV_LIMIT",
    "ChoiceOption",
    "ColourOption",
    "ColourStatsOption",
    "CurveOption",
    "FloatOption",
    "GRADIENT_NAMES",
    "GradientOption",
    "IndexOption",
    "IntOption",
    "MAX_POOL_ENTRIES",
    "MAX_RGB_LIST_ENTRIES",
    "MIN_POOL_ENTRIES",
    "Option",
    "OptionHolder",
    "OptionState",
    "POOL_HALVES",
    "POOL_WEIGHT_RANGE",
    "PoolOption",
    "REMAP_LENGTH",
    "RemapOption",
    "RgbListOption",
    "TEXT_MAX_LENGTH",
    "TextOption",
    "fresh_value",
    "validate_colour_stats",
    "validate_pool",
    "validate_remap",
    "validate_rgb_list",
]
