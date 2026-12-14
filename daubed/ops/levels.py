"""Levels: input black, gamma and white, and output black and white, per
channel, over a master that composes on top of the three.

The arithmetic is in `core/levels.py`; this module is the operation shell.

**Twenty-one flat options**: twenty knobs (`{channel}_{knob}`, five across
`rgb`, `red`, `green` and `blue`), then `brightness_only`, which has no
channel prefix so nothing parsing `{channel}_{knob}` names mistakes it for a
knob. All are declared even though the hand-built dialog is the one
that shows them. `set_option` is the only clamping seam the program has and
it raises on an undeclared name, `apply` stays drivable with a literal dict,
and the window's one cached instance per operation makes the values stick
across reopenings for free. Operation options are never persisted, so there
is no settings file for twenty-one names to bloat.

**Gamma is stored one way only, Paint.NET's** (above 1 darkens), in options,
presets, macros and scripts alike. A preference may show the Gamma box the
Photoshop way, as the reciprocal; `shown_gamma` and `stored_gamma` convert at
that box and nowhere else, so what a stored value does to an image never
depends on the preference.

Palette space on an indexed document and pixel space on a truecolour one,
honouring the selection, through `palette_space.apply_rgb_transform`, which
this only supplies the transform for. Alpha is never touched.
"""

from __future__ import annotations

import dataclasses
from typing import Any

from daubed.core.levels import (
    BRIGHTNESS_ONLY,
    CHANNELS,
    DEFAULTS,
    GAMMA_DECIMALS,
    GAMMA_RANGE,
    KNOBS,
    is_identity,
    levels_transform,
)
from daubed.core.options import BoolOption, FloatOption, IntOption
from daubed.ops.base import (
    CATEGORY_TONE,
    MENU_ADJUSTMENTS,
    PRESET_HELP,
    WRITES_PALETTE_ON_INDEXED,
    Availability,
    HelpEntry,
    Operation,
)
from daubed.ops.palette_space import apply_rgb_transform, refuse_indexed_selection

DESCRIPTION = "Levels"

#: How each channel is named in a label.
CHANNEL_LABELS = {"rgb": "RGB", "red": "Red", "green": "Green", "blue": "Blue"}

#: How each knob is named in a label.
KNOB_LABELS = {
    "in_black": "input black",
    "in_white": "input white",
    "gamma": "gamma",
    "out_black": "output black",
    "out_white": "output white",
}

#: The two ways the Gamma box can be numbered. Stored values are always
#: Paint.NET's (`t ** gamma`, above 1 darkens); Photoshop's is the reciprocal.
GAMMA_NUMBERINGS = ("paintnet", "photoshop")

#: The grid a gamma is typed and dragged on, in whichever numbering shows.
SHOWN_GAMMA_DECIMALS = 2

#: What "RGB changes brightness only" does; the help entry's text.
BRIGHTNESS_ONLY_TIP = (
    "Apply the RGB input black, white and gamma to each colour's brightness "
    "and keep its hue, and its saturation unless it is too bright to fit, "
    "so brightening does not pale the colours. The RGB output black and white, "
    "and Red, Green and Blue, still change each channel."
)

#: What each point picker does: its button's tooltip and its help entry.
PICK_TIPS = {
    "black": "Click a pixel that should be black: each colour channel's input "
    "black is set to its level there. The RGB channel is left alone.",
    "grey": "Click a pixel that should be neutral grey: each colour channel's "
    "gamma is set so it comes out grey at the same brightness.",
    "white": "Click a pixel that should be white: each colour channel's input "
    "white is set to its level there.",
}

#: What the Gamma box means, per numbering.
GAMMA_TIPS = {
    "paintnet": "Above 1 darkens the midtones, below 1 brightens them.",
    "photoshop": "Above 1 brightens the midtones, below 1 darkens them.",
}


def _known_numbering(numbering: str) -> str:
    return numbering if numbering in GAMMA_NUMBERINGS else "paintnet"


def shown_gamma(stored: float, numbering: str) -> float:
    """The number the Gamma box shows for a stored gamma, unrounded."""
    stored = float(stored)
    return 1.0 / stored if _known_numbering(numbering) == "photoshop" else stored


def stored_gamma(shown: float, numbering: str) -> float:
    """The stored gamma for a number typed or dragged in `numbering`.

    The shown value snaps to its own 0.01 grid first, then converts, then
    lands on the stored grid, so it is already what `clamp` would make it.
    It is clamped to the range before the reciprocal too, which keeps a far
    drag from dividing by a value rounded to zero.
    """
    minimum, maximum = GAMMA_RANGE
    shown = round(min(maximum, max(minimum, float(shown))), SHOWN_GAMMA_DECIMALS)
    if _known_numbering(numbering) == "photoshop":
        shown = 1.0 / shown
    return round(min(maximum, max(minimum, shown)), GAMMA_DECIMALS)


def shown_gamma_decimals(stored: float, numbering: str) -> int:
    """How many decimals the Gamma box shows: 2 when the stored value is
    exactly what typing its 2-decimal form would store, else 3.

    A value made under the other numbering is generally off this one's grid,
    and rounding it to 2 for display can hide up to 5 output levels where 3
    hides at most 1. Asked of the stored value, never of the box's number,
    which Qt has already rounded to the decimals it shows.
    """
    shown = round(shown_gamma(stored, numbering), SHOWN_GAMMA_DECIMALS)
    if float(stored) == stored_gamma(shown, numbering):
        return SHOWN_GAMMA_DECIMALS
    return SHOWN_GAMMA_DECIMALS + 1


def option_name(channel: str, knob: str) -> str:
    """The flat option name for one knob on one channel."""
    return f"{channel}_{knob}"


def _option(channel: str, knob: str):
    name = option_name(channel, knob)
    label = f"{CHANNEL_LABELS[channel]} {KNOB_LABELS[knob]}"
    if knob == "gamma":
        minimum, maximum = GAMMA_RANGE
        return FloatOption(
            name=name,
            label=label,
            minimum=minimum,
            maximum=maximum,
            default=DEFAULTS[knob],
            # Four so the Photoshop numbering's reciprocal round-trips exactly.
            decimals=GAMMA_DECIMALS,
            # The arrows move a tenth; typing and marker drags keep the 0.01 grid.
            step=0.1,
            tip=GAMMA_TIPS["paintnet"],
        )
    return IntOption(
        name=name, label=label, minimum=0, maximum=255, default=int(DEFAULTS[knob])
    )


class LevelsOperation(Operation):
    name = "levels"
    writes = WRITES_PALETTE_ON_INDEXED
    title = "Levels..."
    help_page = "09-changing-the-whole-image"
    menu = MENU_ADJUSTMENTS
    category = CATEGORY_TONE
    icon = "adjust-levels"
    dialog = "levels"
    presets = True
    status_tip = (
        "Remap each channel's black point, white point and midtones. Alpha "
        "and the palette length are untouched."
    )

    def options_schema(self) -> tuple[IntOption | FloatOption | BoolOption, ...]:
        knobs = tuple(_option(channel, knob) for channel in CHANNELS for knob in KNOBS)
        return knobs + (
            BoolOption(
                name=BRIGHTNESS_ONLY,
                label="RGB changes brightness only",
                default=False,
                tip=BRIGHTNESS_ONLY_TIP,
            ),
        )

    def help_entries(self, gamma_numbering: str = "paintnet") -> tuple[HelpEntry, ...]:
        """The dialog's own controls: one set of five boxes re-pointed by
        Channel, so the twenty knobs would be the wrong unit here.

        Gamma's entry reads the way `gamma_numbering` numbers the box, and
        states its range on the 2-decimal grid the box is typed on rather
        than the stored one."""
        schema = {option.name: option for option in self.options_schema()}

        def knob(knob_name):
            return schema[option_name("rgb", knob_name)]

        gamma = dataclasses.replace(knob("gamma"), decimals=SHOWN_GAMMA_DECIMALS)
        gamma_tip = GAMMA_TIPS[_known_numbering(gamma_numbering)]

        return (
            HelpEntry("Preset", PRESET_HELP + " A preset here holds all four channels."),
            HelpEntry(
                "Channel",
                "Which channel the histograms and boxes below show and change. "
                "RGB applies on top of the separate Red, Green and Blue settings.",
            ),
            HelpEntry("RGB changes brightness only", BRIGHTNESS_ONLY_TIP),
            HelpEntry(
                "Histogram",
                "How many pixels sit at each level of the channel showing (or, with "
                "RGB showing and RGB changes brightness only ticked, each colour's "
                "brightness). Drag "
                "a marker under it to set the box of the same name.",
                "Input",
            ),
            HelpEntry(
                "Black",
                "Levels at or below this become black (the output black).",
                "Input",
                knob("in_black"),
            ),
            HelpEntry("Gamma", gamma_tip, "Input", gamma),
            HelpEntry(
                "White",
                "Levels at or above this become white (the output white).",
                "Input",
                knob("in_white"),
            ),
            HelpEntry(
                "Histogram",
                "The same pixels after these settings, so you can see the result. "
                "Drag its markers to set Output Black and White.",
                "Output",
            ),
            HelpEntry(
                "Black",
                "The darkest level the channel is given. Raise it to fade the shadows.",
                "Output",
                knob("out_black"),
            ),
            HelpEntry(
                "White",
                "The lightest level the channel is given. Lower it to dim the highlights.",
                "Output",
                knob("out_white"),
            ),
            HelpEntry(
                "Pick Black",
                PICK_TIPS["black"] + " Picking reads the original image and needs X11.",
                "Input",
            ),
            HelpEntry(
                "Pick Grey",
                PICK_TIPS["grey"],
                "Input",
            ),
            HelpEntry(
                "Pick White",
                PICK_TIPS["white"],
                "Input",
            ),
            HelpEntry(
                "Auto Contrast",
                "Set the RGB black and white points from this image, as "
                "Adjustments > Tone > Auto Contrast does, keeping its colour. It "
                "unticks RGB changes brightness only. Cancel still leaves the "
                "image alone.",
            ),
            HelpEntry(
                "Auto Level",
                "Set each colour channel's black and white points from this image, "
                "as Adjustments > Tone > Auto Level does. Cancel still leaves the "
                "image alone.",
            ),
            HelpEntry(
                "Auto Level and Midtones",
                "Set each colour channel's black and white points, and its gamma "
                "so its average lands on middle grey, from this image, as "
                "Adjustments > Tone > Auto Level and Midtones does. Cancel still "
                "leaves the image alone.",
            ),
        )

    def availability(self, document) -> Availability:
        return refuse_indexed_selection(document)

    def preview_transform(self, values: dict[str, Any], document):
        """The same transform `apply` runs, built through the same call."""
        return levels_transform(values)

    def apply(self, document, values) -> bool:
        """The identity early-out is an optimisation, not the correctness
        mechanism: both apply paths already compare before and after and
        decline to record a no-op, which also covers a non-identity table that
        happens to move none of the colours this document holds."""
        if is_identity(values):
            return False
        return apply_rgb_transform(document, levels_transform(values), description=DESCRIPTION)


__all__ = [
    "GAMMA_NUMBERINGS",
    "GAMMA_TIPS",
    "PICK_TIPS",
    "LevelsOperation",
    "option_name",
    "shown_gamma",
    "shown_gamma_decimals",
    "stored_gamma",
]
