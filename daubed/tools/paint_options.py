"""The paint options several tools share, declared once each.

A tool that offers Anti-alias, Hardness, Edge or Blend takes its schema entry
from here rather than writing its own, so two tools offering the same option
cannot drift apart in range, default or wording. A tool may still pass its own
tip where its behaviour genuinely differs (Text's Anti-alias explains glyph
edges, the Eraser's Edge erases), or its own default (each tool's hardness has
the one it was tuned to).

The derivations beside them (`derived_antialias`, `derived_hardness`,
`effective_edge`) are what the paint path actually uses, as pure functions, so
a tool that is not a stroke (the Line) derives exactly what the Brush does.

`blend_option` lives in `paint_blend` beside the logic that resolves it, and
is re-exported here so a tool imports all of its paint options from one place.
"""

from __future__ import annotations

from daubed.core.layer import PixelKind
from daubed.core.options import BoolOption, ChoiceOption, IntOption, OptionState
from daubed.core.stamp import TIP_ROUND
from daubed.tools.paint_blend import blend_option

__all__ = [
    "EDGE_CHOICES",
    "EDGE_TIP",
    "HARDNESS_TIP",
    "INDEXED_FORCES_STIPPLE",
    "PAINT_ANTIALIAS_TIP",
    "antialias_option",
    "blend_option",
    "derived_antialias",
    "derived_hardness",
    "edge_option",
    "edge_option_state",
    "effective_edge",
    "hardness_option",
]

PAINT_ANTIALIAS_TIP = (
    "Soften the rim independently of hardness. Off by "
    "default: hard edges are what pixel art is made of. From 3 px only "
    "the Round tip has a rim to soften."
)

#: "A hard edge", not "a hard disc": a translucent colour still blends at 100,
#: and a Square tip is no disc.
HARDNESS_TIP = "How much of the dab is solid before the edge fades. 100 is a hard edge."

EDGE_CHOICES = (("smooth", "Smooth"), ("stipple", "Stipple"))

EDGE_TIP = "How a partly covered pixel is painted. Indexed images always stipple."

#: Why an indexed document cannot offer a smooth edge. Short, because it is
#: what someone reads while hovering a greyed combo.
INDEXED_FORCES_STIPPLE = "An indexed image has no colours to fade through."


def antialias_option(tip: str = PAINT_ANTIALIAS_TIP) -> BoolOption:
    return BoolOption(name="antialias", label="Anti-alias", default=False, tip=tip)


def hardness_option(default: int) -> IntOption:
    return IntOption(
        name="hardness",
        label="Hardness",
        minimum=0,
        maximum=100,
        slider=True,
        default=default,
        suffix=" %",
        tip=HARDNESS_TIP,
    )


def edge_option(tip: str = EDGE_TIP) -> ChoiceOption:
    return ChoiceOption(
        name="edge", label="Edge", choices=EDGE_CHOICES, default="smooth", tip=tip
    )


def effective_edge(tool, document) -> str:
    """`edge` as the paint path will actually use it: Stipple on an indexed
    document, else the stored value.

    Derived rather than enforced on the way in, so the stored value keeps
    meaning what the user chose. Opening an indexed file must not silently
    rewrite a truecolour preference.
    """
    if document is not None and document.kind is PixelKind.INDEX8:
        return "stipple"
    return tool.option("edge")


def edge_option_state(tool, document) -> OptionState:
    """Edge greys on every indexed document, whatever is stored: a live combo
    there would offer a Smooth that cannot paint."""
    forced = document is not None and document.kind is PixelKind.INDEX8
    return OptionState(
        enabled=not forced,
        value=effective_edge(tool, document),
        reason=INDEXED_FORCES_STIPPLE if forced else "",
    )


def derived_antialias(stored: bool, side: int, tip: str) -> bool:
    """Whether a dab `side` wide in `tip` carries an anti-aliased rim, given
    the stored Anti-alias.

    At sides 1 and 2 every tip is the same block, so every tip takes the Round
    rim there. From side 3 up only Round has one: `dab_coverage` refuses the
    other tips outright (a Square's rim would be a uniform half-strength
    border and a Full round's spills past even the rim's wider box).
    """
    if not stored:
        return False
    return side <= 2 or tip == TIP_ROUND


def derived_hardness(stored: int, side: int, antialias: bool) -> int:
    """Hardness as the paint path uses it: 100 at sides 1 and 2, where a dab
    has no edge, whatever is stored, unless anti-aliased (`antialias` being
    `derived_antialias`'s answer).

    The stored value paints the same there without Anti-alias, since the
    kernel is 1.0 at every hardness, and reading 100 keeps an opaque Normal
    small dab on the hard write. Anti-aliased, the stored value applies.
    """
    if side <= 2 and not antialias:
        return 100
    return int(stored)
