"""Recolour goals: a described result ("the dark reds change colour to blue",
"darker", "warmer") and the route that compiles it to the Recolour Wizard's
ordinary controls, Quick adjust amounts and at most one step.

**A goal leaves amounts, not a target.** `route` says what to aim and with
which knobs; `ops/aim.py`'s `goal_aim` solves them through the region's run
and hands back plain Quick values and a step, so a saved recipe gives every
image the same shift (frames of one actor must not flicker).

**A route is a pure function of the goal, the region's pre-goal figures and
its pre-goal Quick values.** A relative goal (darker, more contrast) measures
from and adds to that base, never to its own earlier effect, so changing a
goal replaces it rather than stacking a second one on top.

**Whether a colour change also moves light, dark and vividness is never
implied.** One verb, change colour to, with two ticks: Keep light and dark,
Keep vividness. Hue is always aimed. A kept figure is aimed at where the
region stood, not left unaimed: a colour reached half way and blended from
red toward blue darkens on the way (lightness 50 to about 35), so an unaimed
"kept" figure drifts on any soft-edged region.

**Which change colour to route applies**, first match:

1. the target is grey (a greys word, or a colour too grey to have a hue):
   saturation and lightness are aimed at the target's, whatever the region;
2. the region is grey (no hue, or average chroma below the greys' bound of
   10): a Colorize step at the target hue, its Saturation solved, since a
   grey has no hue to rotate;
3. otherwise Quick hue, saturation and lightness are aimed.

A greys region usually still has a measurable hue, so rule 2 reads its chroma
too. Colorize's own Saturation is HLS saturation, a different scale from the
chroma the figures use, so it is solved rather than copied.

The figures are `target_solve`'s: hue in degrees, saturation as chroma and
HLS lightness, both percent.

Qt-free, like the rest of `core/`. Never imports `ops/`, so a step is
`(operation name, values)` here, not a macro step.
"""

from __future__ import annotations

import colorsys
from collections.abc import Mapping
from dataclasses import dataclass, field

from daubed.core.colour_words import (
    BLACK,
    DARK,
    FAMILIES,
    GREY_CHROMA,
    GREYS,
    LIGHT,
    PLAIN,
    WHITE,
    WORDS,
    classify,
    label,
)
from daubed.core.recolour_regions import QUICK_LIMITS, Quick
from daubed.core.target_solve import DEAD_BAND, NO_HUE_NOTE, Stats, Target, targets_from_colour

# Verbs.

CHANGE_COLOUR = "change colour to"
DARKER, LIGHTER = "darker", "lighter"
MIDTONES_DARKER, MIDTONES_LIGHTER = "midtones darker", "midtones lighter"
MORE_VIVID, MUTED, GREY = "more vivid", "muted", "grey"
WARMER, COOLER = "warmer", "cooler"
SHADE, TINT, TONE, TINT_WITH = "shade", "tint", "tone", "tint with"
MORE_CONTRAST, LESS_CONTRAST = "more contrast", "less contrast"

#: Every verb, in the order a goal dialog lists them.
VERBS = (
    CHANGE_COLOUR, DARKER, LIGHTER, MIDTONES_DARKER, MIDTONES_LIGHTER,
    MORE_VIVID, MUTED, GREY, WARMER, COOLER, SHADE, TINT, TONE, TINT_WITH,
    MORE_CONTRAST, LESS_CONTRAST,
)
#: The verbs that need a target colour.
TARGET_VERBS = frozenset({CHANGE_COLOUR, TINT_WITH})
#: The verbs that take a strength.
STRENGTH_VERBS = frozenset(set(VERBS) - {CHANGE_COLOUR, GREY})

# Strengths.

SLIGHTLY, MODERATELY, STRONGLY = "slightly", "moderately", "strongly"
STRENGTHS = (SLIGHTLY, MODERATELY, STRONGLY)

#: Per strength: points of lightness or saturation, degrees of hue, percent
#: of Tint amount, and contrast.
_POINTS = dict(zip(STRENGTHS, (8, 16, 30), strict=True))
_DEGREES = dict(zip(STRENGTHS, (10, 20, 40), strict=True))
_TINT_AMOUNT = dict(zip(STRENGTHS, (15, 30, 50), strict=True))
_CONTRAST = dict(zip(STRENGTHS, (10, 25, 50), strict=True))

#: Where warmer and cooler head: orange and the blue opposite it.
WARM_HUE, COOL_HUE = 30.0, 210.0
#: A hue this close to exactly opposite a pole goes the way that avoids green.
OPPOSITE_TOLERANCE = 1.0

#: The chroma a grey region lands on when changed to a colour with Keep
#: vividness ticked: a grey has no vividness of its own to keep.
GREY_KEPT_CHROMA = 35.0

#: The Tint colours of shade, tint and tone.
_TINT_COLOURS = {SHADE: (0, 0, 0), TINT: (255, 255, 255), TONE: (128, 128, 128)}

#: Said when a goal finds the region already as far as it goes.
ALREADY = "These colours are already as {} as this goes."
ALREADY_WARM = ALREADY.format("warm")
ALREADY_COOL = ALREADY.format("cool")
CONTRAST_LIMIT = "Contrast is already at its limit."
#: The word `ALREADY` takes per relative verb.
_ALREADY_WORDS = {
    DARKER: "dark", LIGHTER: "light", MIDTONES_DARKER: "dark", MIDTONES_LIGHTER: "light",
    MORE_VIVID: "vivid", MUTED: "muted", GREY: "grey",
}

# Targets.

WORD, TIERED, COLOUR = "word", "tiered", "colour"

#: The tiers a target word can name per family: the ones `classify` gives
#: that family. A dark orange is a brown, and pinks are light by definition.
_TIERS_OF = {
    GREYS: (BLACK, DARK, PLAIN, LIGHT, WHITE),
    "browns": (DARK, PLAIN),
    "oranges": (PLAIN, LIGHT),
    "pinks": (PLAIN, LIGHT),
}
#: A tiered target's lightness, mid-tier; black and white at 8 and 94 rather
#: than 0 and 100, so shading survives the move.
TIER_LIGHTNESS = {BLACK: 8, DARK: 25, PLAIN: 50, LIGHT: 75, WHITE: 94}


def tiers_of(family: str) -> tuple[str, ...]:
    """The tiers a target word can carry for `family`, darkest first."""
    if family not in FAMILIES:
        raise ValueError(f"{family!r} is not a colour family")
    return _TIERS_OF.get(family, (DARK, PLAIN, LIGHT))


def _word_colour(family: str, tier: str | None) -> tuple[int, int, int]:
    if family == GREYS:
        if tier in (None, PLAIN):
            return WORDS["greys"].target
        if tier in (BLACK, WHITE):
            return WORDS[f"{tier}s"].target
        level = round(TIER_LIGHTNESS[tier] / 100 * 255)
        return (level, level, level)
    colour = WORDS[family].target
    if tier in (None, PLAIN):
        return colour
    # The family's own colour at the tier's lightness, keeping its HLS hue
    # and saturation, so a dark blue reads as the same blue darkened.
    hue, _light, saturation = colorsys.rgb_to_hls(*(v / 255 for v in colour))
    rgb = colorsys.hls_to_rgb(hue, TIER_LIGHTNESS[tier] / 100, saturation)
    return tuple(round(v * 255) for v in rgb)


@dataclass(frozen=True)
class GoalTarget:
    """A destination colour as the user gave it: a family word ("blue"), a
    tiered word ("light blue") or an RGB from a swatch or a pick. The kind
    decides the Keep ticks' defaults and how a reopened goal fills in."""

    family: str | None = None
    tier: str | None = None
    rgb: tuple[int, int, int] | None = None

    def __post_init__(self):
        if self.rgb is not None:
            if self.family is not None or self.tier is not None:
                raise ValueError("a target is a word or a colour, not both")
            rgb = tuple(int(v) for v in self.rgb[:3])
            if len(rgb) != 3 or not all(0 <= v <= 255 for v in rgb):
                raise ValueError(f"{self.rgb!r} is not an RGB colour")
            object.__setattr__(self, "rgb", rgb)
            return
        if self.family is None:
            raise ValueError("a target needs a colour word or a colour")
        tier = None if self.tier == PLAIN else self.tier
        if tier is not None and tier not in tiers_of(self.family):
            raise ValueError(f"{self.family} has no {tier} tier to aim at")
        object.__setattr__(self, "tier", tier)

    @classmethod
    def word(cls, family: str, tier: str | None = None) -> GoalTarget:
        return cls(family=family, tier=tier)

    @classmethod
    def colour(cls, rgb) -> GoalTarget:
        return cls(rgb=tuple(rgb[:3]))

    @property
    def kind(self) -> str:
        if self.rgb is not None:
            return COLOUR
        return WORD if self.tier is None else TIERED

    @property
    def colour_rgb(self) -> tuple[int, int, int]:
        """The colour aimed at."""
        return self.rgb if self.rgb is not None else _word_colour(self.family, self.tier)

    @property
    def figures(self) -> dict:
        """`{"hue", "saturation", "lightness"}` of the colour, hue None for a grey."""
        return targets_from_colour(self.colour_rgb)

    @property
    def is_grey(self) -> bool:
        """A greys word, or a colour too grey to have a hue."""
        if self.family is not None:
            return self.family == GREYS
        return self.figures["hue"] is None

    @property
    def label(self) -> str:
        """"blue", "light blue", "black"; a colour as `#rrggbb`."""
        if self.rgb is not None:
            return "#{:02x}{:02x}{:02x}".format(*self.rgb)
        return label(self.family, self.tier, plural=False)


def keep_defaults(target: GoalTarget) -> tuple[bool, bool]:
    """`(keep_light, keep_vividness)` as a goal dialog first ticks them for
    `target`: a family word keeps both, a tiered word aims lightness since
    the user named a tier, and a swatch or picked colour aims both. A grey
    target has neither to keep (its route aims both)."""
    if target.is_grey:
        return False, False
    if target.kind == WORD:
        return True, True
    if target.kind == TIERED:
        return False, True
    return False, False


@dataclass(frozen=True)
class Goal:
    """A described result. `target` is read by the verbs in `TARGET_VERBS`,
    the Keep ticks by change colour to (None takes `keep_defaults`),
    `strength` by `STRENGTH_VERBS`."""

    verb: str
    target: GoalTarget | None = None
    keep_light: bool | None = None
    keep_vividness: bool | None = None
    strength: str = MODERATELY

    def __post_init__(self):
        # An unset tick takes `keep_defaults`, as the dialog first ticks it.
        light, vividness = keep_defaults(self.target) if self.target else (True, True)
        if self.keep_light is None:
            object.__setattr__(self, "keep_light", light)
        if self.keep_vividness is None:
            object.__setattr__(self, "keep_vividness", vividness)
        if self.verb not in VERBS:
            raise ValueError(f"{self.verb!r} is not a goal this program has")
        if self.verb in TARGET_VERBS and self.target is None:
            raise ValueError(f"{self.verb} needs a target colour")
        if self.strength not in STRENGTHS:
            raise ValueError(f"{self.strength!r} is not a strength")


# Routes.

@dataclass(frozen=True)
class Route:
    """What a goal compiles to before anything is solved.

    `target` is the figures to aim (empty when nothing is solved).
    `quick_knobs` are the Quick fields the solve varies, from their pre-goal
    values; `step_knob` the solve knob that drives the step instead
    (`"saturation"` for Colorize's Saturation, `"midtones"` for Hue /
    Saturation's Midtones), its option named the same. `quick` holds Quick
    fields set outright, `step` the goal's own step as `(operation, values)`
    with the step knob's starting value, and `notes` what the dialog says
    about the route itself."""

    target: Target = Target()
    quick_knobs: tuple[str, ...] = ()
    step_knob: str | None = None
    quick: Mapping[str, int] = field(default_factory=dict)
    step: tuple[str, Mapping] | None = None
    notes: tuple[str, ...] = ()

    @property
    def lightness_knob(self) -> str:
        return "midtones" if self.step_knob == "midtones" else "lightness"


def _clamp(value: float, low: float = 0.0, high: float = 100.0) -> float:
    return max(low, min(high, float(value)))


def _wrap(degrees: float) -> float:
    return (degrees + 180.0) % 360.0 - 180.0


def is_grey_region(stats: Stats) -> bool:
    """Rule 2: no hue at all, or an average chroma below the greys' bound."""
    return stats.hue is None or stats.saturation < GREY_CHROMA


def _change_colour(goal: Goal, stats: Stats) -> Route:
    figures = goal.target.figures
    if goal.target.is_grey:
        return Route(Target(saturation=float(figures["saturation"]),
                            lightness=float(figures["lightness"])),
                     quick_knobs=("saturation", "lightness"))
    lightness = stats.lightness if goal.keep_light else float(figures["lightness"])
    if is_grey_region(stats):
        chroma = GREY_KEPT_CHROMA if goal.keep_vividness else float(figures["saturation"])
        return Route(
            Target(saturation=chroma, lightness=lightness),
            quick_knobs=("lightness",),
            step_knob="saturation",
            step=("colorize", {"hue": int(figures["hue"]), "saturation": 50}),
        )
    saturation = stats.saturation if goal.keep_vividness else float(figures["saturation"])
    return Route(
        Target(hue=float(figures["hue"]), saturation=saturation, lightness=lightness),
        quick_knobs=("hue", "saturation", "lightness"),
    )


def _temperature(goal: Goal, stats: Stats) -> Route:
    if stats.hue is None:
        return Route(notes=(NO_HUE_NOTE,))
    pole, other = (WARM_HUE, COOL_HUE) if goal.verb == WARMER else (COOL_HUE, WARM_HUE)
    distance = _wrap(pole - stats.hue)
    if abs(_wrap(other - stats.hue)) <= OPPOSITE_TOLERANCE:
        # From the far pole, go the way round that does not pass through
        # green (120): up for warmer, down for cooler.
        distance = 180.0 if goal.verb == WARMER else -180.0
    if abs(distance) < 0.5:
        return Route(notes=(ALREADY_WARM if goal.verb == WARMER else ALREADY_COOL,))
    turn = min(_DEGREES[goal.strength], abs(distance))
    hue = (stats.hue + (turn if distance > 0 else -turn)) % 360.0
    return Route(Target(hue=hue), quick_knobs=("hue",))


def _relative(goal: Goal, stats: Stats, figure: str, wanted: float, **fields) -> Route:
    """A route aiming `figure` at `wanted`, kept to 0..100, saying so when
    the region already stands there."""
    wanted = _clamp(wanted)
    notes = ()
    if abs(getattr(stats, figure) - wanted) <= DEAD_BAND:
        notes = (ALREADY.format(_ALREADY_WORDS[goal.verb]),)
    return Route(Target(**{figure: wanted}), notes=notes, **fields)


def route(goal: Goal, stats: Stats, base: Quick) -> Route:
    """What `goal` compiles to on a region whose pre-goal figures are
    `stats` under its pre-goal Quick values `base` (module docstring)."""
    verb = goal.verb
    points = _POINTS[goal.strength]
    if verb == CHANGE_COLOUR:
        return _change_colour(goal, stats)
    if verb in (DARKER, LIGHTER):
        sign = -1 if verb == DARKER else 1
        return _relative(goal, stats, "lightness", stats.lightness + sign * points,
                         quick_knobs=("lightness",))
    if verb in (MIDTONES_DARKER, MIDTONES_LIGHTER):
        sign = -1 if verb == MIDTONES_DARKER else 1
        return _relative(goal, stats, "lightness", stats.lightness + sign * points,
                         step_knob="midtones", step=("hue_saturation", {"midtones": 0}))
    if verb in (MORE_VIVID, MUTED, GREY):
        wanted = 0.0 if verb == GREY else stats.saturation + (points if verb == MORE_VIVID
                                                               else -points)
        return _relative(goal, stats, "saturation", wanted, quick_knobs=("saturation",))
    if verb in (WARMER, COOLER):
        return _temperature(goal, stats)
    if verb in (SHADE, TINT, TONE, TINT_WITH):
        colour = goal.target.colour_rgb if verb == TINT_WITH else _TINT_COLOURS[verb]
        return Route(step=("tint", {"colour": (*colour, 255),
                                    "amount": _TINT_AMOUNT[goal.strength]}))
    sign = 1 if verb == MORE_CONTRAST else -1
    low, high = QUICK_LIMITS["contrast"]
    contrast = int(_clamp(base.contrast + sign * _CONTRAST[goal.strength], low, high))
    notes = (CONTRAST_LIMIT,) if contrast == base.contrast else ()
    return Route(quick={"contrast": contrast}, notes=notes)


# Words for a goal and what it made.

def describe(goal: Goal) -> str:
    """The goal in words, lower case: "change colour to blue, keep light and
    dark", "darker, moderately", "tint with #3366cc, strongly"."""
    if goal.verb == CHANGE_COLOUR:
        words = f"{CHANGE_COLOUR} {goal.target.label}"
        if goal.target.is_grey:
            return words
        if goal.keep_light and goal.keep_vividness:
            return words + ", keep light, dark and vividness"
        if goal.keep_light or goal.keep_vividness:
            return words + (", keep light and dark" if goal.keep_light else ", keep vividness")
        return words
    words = f"{TINT_WITH} {goal.target.label}" if goal.verb == TINT_WITH else goal.verb
    return words if goal.verb not in STRENGTH_VERBS else f"{words}, {goal.strength}"


def _classified(stats: Stats) -> tuple[str, str]:
    # No hue means nothing had one: a grey, whichever hue is passed.
    return classify(stats.hue or 0.0, stats.saturation, stats.lightness)


def region_name(goal: Goal, before: Stats, after: Stats) -> str:
    """A goal-made region's name, from what its colours are and what they end
    up as ("Dark reds to dark blue"), never from the name the region has, so a
    changed goal does not stack. When the colours keep their family and tier
    (more contrast, a slight warming) the goal says what changed instead:
    "Reds, more contrast"."""
    source, outcome = _classified(before), _classified(after)
    if source == outcome:
        verb = goal.verb if goal.verb not in TARGET_VERBS else describe(goal)
        return f"{label(*source)}, {verb}"
    return f"{label(*source)} to {label(*outcome, plural=False)}"


__all__ = [
    "CHANGE_COLOUR", "COLOUR", "GREY_KEPT_CHROMA", "STRENGTHS",
    "STRENGTH_VERBS", "TARGET_VERBS", "TIERED", "TIER_LIGHTNESS", "VERBS", "WORD",
    "Goal", "GoalTarget", "Route", "describe", "is_grey_region", "keep_defaults",
    "region_name", "route", "tiers_of",
]
