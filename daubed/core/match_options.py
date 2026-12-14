"""The colour-matching options, declared once for every reader of them.

The fill, the wand and Recolour show these as tool options, and the macro
selection commands carry them as step values, so the declarations live here,
below both `tools/` and `ops/`, rather than in one tool that the others
import. `match_spec_from` turns a plain values dict into the matcher's
`MatchSpec`, so a tool and a command reading the same values cannot disagree
about which half of the group is in force.

The Alpha mode is part of the same group in practice: it decides whether
fully transparent pixels all match one another, which `core/region.py`'s
`matching_value` applies on top of the colour distance.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from daubed.core.colour_match import MODE_PER_CHANNEL, MatchSpec
from daubed.core.options import BoolOption, ChoiceOption, IntOption

#: Fully transparent pixels all count as matching one another. The reference
#: editor's default, and this program's.
ALPHA_MODE_PREMULTIPLIED = "premultiplied"

#: Fully transparent pixels must also match on colour channels to count as
#: matching. `tools/fill.py`'s module docstring says what this does and does
#: not change.
ALPHA_MODE_STRAIGHT = "straight"

#: The option name, shared by every schema that carries it: one entry, reused
#: rather than declared twice, so label and tip cannot drift apart. Each tool
#: still keeps its own stored value.
ALPHA_MODE_OPTION = "alpha_mode"

ALPHA_MODE_TIP = (
    "Premultiplied: every fully transparent pixel matches every other one, "
    "whatever its colour. Straight: a fully transparent pixel only matches "
    "another of the same colour."
)

#: The schema entry itself, built once and referenced from every schema
#: rather than constructed again. Each holder still seeds its own stored
#: value from it, the way `OptionHolder.__init__` seeds every option.
ALPHA_MODE_SCHEMA = ChoiceOption(
    name=ALPHA_MODE_OPTION,
    label="Alpha mode",
    choices=(
        (ALPHA_MODE_PREMULTIPLIED, "Premultiplied"),
        (ALPHA_MODE_STRAIGHT, "Straight"),
    ),
    default=ALPHA_MODE_PREMULTIPLIED,
    tip=ALPHA_MODE_TIP,
)

#: The tolerance group's option names. A tool strip shows Tolerance with a
#: button beside it, and the per-channel switch and limits in that button's
#: popup.
TOLERANCE_OPTION = "tolerance"
PER_CHANNEL_OPTION = "per_channel"
HUE_TOLERANCE_OPTION = "hue_tolerance"
SATURATION_TOLERANCE_OPTION = "saturation_tolerance"
VALUE_TOLERANCE_OPTION = "value_tolerance"
ALPHA_TOLERANCE_OPTION = "alpha_tolerance"
CHANNEL_LIMIT_OPTIONS = (
    HUE_TOLERANCE_OPTION,
    SATURATION_TOLERANCE_OPTION,
    VALUE_TOLERANCE_OPTION,
    ALPHA_TOLERANCE_OPTION,
)
TOLERANCE_GROUP = "tolerance"

PER_CHANNEL_TIP = (
    "Compare hue, saturation, value and alpha against separate limits "
    "instead of one Tolerance."
)
HUE_TOLERANCE_TIP = (
    "How far round the colour wheel a hue may be from the matched colour's; "
    "100 % ignores hue. Greys match only greys below 100 %."
)
SATURATION_TOLERANCE_TIP = (
    "How far saturation may differ from the matched colour's; 100 % ignores it."
)
VALUE_TOLERANCE_TIP = (
    "How far brightness (the largest of red, green and blue) may differ; "
    "100 % ignores it."
)
ALPHA_TOLERANCE_TIP = (
    "How far alpha may differ; 0 % keeps an antialiased edge apart from the "
    "solid body it fringes."
)


def tolerance_tip(verb: str) -> str:
    """The Tolerance tooltip for a reader whose matching pixels are `verb`
    ("selected", "filled", "recoloured"): the one word the tips differ by,
    before any note of their own."""
    return (
        f"How far a colour may be from the one you click and still be {verb}, "
        "on red, green, blue and alpha alike. 0 % matches exactly (on an indexed "
        "image, the same palette index); above 0 % colours are compared, so "
        "duplicate palette entries join."
    )


def percent_option(name: str, label: str, default: int, tip: str) -> IntOption:
    """One of the tolerance group's 0 to 100 % sliders."""
    return IntOption(
        name=name,
        label=label,
        minimum=0,
        maximum=100,
        default=default,
        suffix=" %",
        tip=tip,
        slider=True,
        group=TOLERANCE_GROUP,
    )


def tolerance_options(verb: str, note: str = "", tip: str = "") -> tuple:
    """The six options as a tuple, for the tail of a schema.

    `verb` is `tolerance_tip`'s; `note` is a sentence appended to the
    Tolerance tip alone, since the channel tips are verb-free already. `tip`
    replaces the Tolerance tip outright, for a reader with no clicked pixel.
    """
    tip = tip or tolerance_tip(verb)
    if note:
        tip = f"{tip} {note}"
    return (
        # One group: Tolerance shows in the strip, the rest in its popup.
        percent_option(TOLERANCE_OPTION, "Tolerance", 0, tip),
        BoolOption(
            name=PER_CHANNEL_OPTION,
            label="Per channel",
            default=False,
            tip=PER_CHANNEL_TIP,
            group=TOLERANCE_GROUP,
        ),
        # Defaults chosen so switching to per-channel matches by hue with no
        # slider touched.
        percent_option(HUE_TOLERANCE_OPTION, "Hue", 10, HUE_TOLERANCE_TIP),
        percent_option(
            SATURATION_TOLERANCE_OPTION, "Saturation", 100, SATURATION_TOLERANCE_TIP
        ),
        percent_option(VALUE_TOLERANCE_OPTION, "Value", 100, VALUE_TOLERANCE_TIP),
        percent_option(ALPHA_TOLERANCE_OPTION, "Alpha", 0, ALPHA_TOLERANCE_TIP),
    )


def match_spec_from(values: Mapping[str, Any]) -> MatchSpec:
    """The tolerance values as the matcher reads them: Tolerance with Per
    channel off, the channel limits with it on. A missing key reads as 0 (as
    off, for Per channel); the half not read has no effect."""
    if values.get(PER_CHANNEL_OPTION):
        return MatchSpec(
            mode=MODE_PER_CHANNEL,
            hue=values.get(HUE_TOLERANCE_OPTION, 0),
            saturation=values.get(SATURATION_TOLERANCE_OPTION, 0),
            value=values.get(VALUE_TOLERANCE_OPTION, 0),
            alpha=values.get(ALPHA_TOLERANCE_OPTION, 0),
        )
    return MatchSpec(tolerance=values.get(TOLERANCE_OPTION, 0))


__all__ = [
    "ALPHA_MODE_OPTION",
    "ALPHA_MODE_PREMULTIPLIED",
    "ALPHA_MODE_SCHEMA",
    "ALPHA_MODE_STRAIGHT",
    "ALPHA_MODE_TIP",
    "ALPHA_TOLERANCE_OPTION",
    "ALPHA_TOLERANCE_TIP",
    "CHANNEL_LIMIT_OPTIONS",
    "HUE_TOLERANCE_OPTION",
    "HUE_TOLERANCE_TIP",
    "PER_CHANNEL_OPTION",
    "PER_CHANNEL_TIP",
    "SATURATION_TOLERANCE_OPTION",
    "SATURATION_TOLERANCE_TIP",
    "TOLERANCE_GROUP",
    "TOLERANCE_OPTION",
    "VALUE_TOLERANCE_OPTION",
    "VALUE_TOLERANCE_TIP",
    "match_spec_from",
    "percent_option",
    "tolerance_options",
    "tolerance_tip",
]
