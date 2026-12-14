"""Curves: a tone curve per channel, in five channel sets, with a live
preview.

The arithmetic is all in `core/tone_curve.py`; this module is the operation
shell around it. What is decided here rather than there:

**Alpha mode is refused on an indexed document, with a reason.** An indexed
palette's alpha column *is* tRNS: `ops/palette_space.py` carries
`trns_length` across untouched by design precisely because deriving it is
what drops or invents transparency. A curve over that column would rewrite
which entries are transparent, which is the punch-a-hole-in-the-image failure
the indices-are-authoritative rule exists to prevent. The other four modes are
fine there, so the refusal is per choice rather than a greyed operation:
greying the whole thing would take RGB, Luminosity, HSV and CMYK away from
every indexed document.

**Truecolour Alpha goes through `ops/alpha_space.py`, not a widened
`apply_rgb_transform`.** That module's contract is RGB-only and its docstring
says the alpha column never reaches a transform; widening it would make that
sentence false for every adjustment relying on it. The split runs on the
column, which is exactly the split this operation needs.

**The four colour modes do not cost the same, and two of them lag a drag.**
Measured over an 800x1100 window of random RGB, one curve per channel,
smooth: RGB 3.8 ms (three gathers), Luminosity 56.5 ms, CMYK 172 ms, HSV
217 ms. The three round-trip modes convert per pixel rather than gathering,
so they are one to two orders of magnitude dearer, and HSV and CMYK take well
over a tenth of a second at that size. The preview builds on a background
worker that keeps only the newest request, so the canvas settles a beat
behind the drag rather than tracking it. Over a palette all four are free
(0.004 to 0.089 ms for 256 entries), which is why an indexed preview needs
none of this.

**Alpha mode previews through the alpha hook, not the colour one.** An
`RgbTransform` never sees alpha, so `preview_transform` answers None there and
`preview_alpha_transform` answers instead; the colour modes are the other way
round. Exactly one of the two is ever set.
"""

from __future__ import annotations

from typing import Any

from daubed.core.options import CurveOption, OptionState
from daubed.core.tone_curve import (
    ALPHA_MODE,
    alpha_lut,
    default_curves,
    rgb_transform,
)
from daubed.ops.alpha_space import apply_alpha_transform
from daubed.ops.base import (
    CATEGORY_TONE,
    MENU_ADJUSTMENTS,
    WRITES_PALETTE_ON_INDEXED,
    Availability,
    Operation,
)
from daubed.ops.palette_space import apply_rgb_transform, refuse_indexed_selection

DESCRIPTION = "Curves"

#: The option this operation declares, and the mode an unusable one falls
#: back to.
OPTION_NAME = "curve"
DEFAULT_MODE = "rgb"
DEFAULT_STYLE = "spline"

ALPHA_ON_INDEXED_REASON = (
    "An indexed palette's alpha column is its transparency chunk, so a curve "
    "over it would change which entries are transparent. Convert to "
    "truecolour first."
)


def default_value() -> dict:
    """The schema default: RGB, smooth, every channel at the identity."""
    return {"mode": DEFAULT_MODE, "style": DEFAULT_STYLE, "channels": default_curves()}


class CurvesOperation(Operation):
    name = "curves"
    writes = WRITES_PALETTE_ON_INDEXED
    title = "Curves..."
    help_page = "09-changing-the-whole-image"
    menu = MENU_ADJUSTMENTS
    category = CATEGORY_TONE
    icon = "adjust-curves"
    presets = True
    status_tip = (
        "Remap each channel through a curve you draw. Previews live on the "
        "canvas."
    )

    def options_schema(self) -> tuple[CurveOption, ...]:
        return (
            CurveOption(
                name=OPTION_NAME,
                label="Curve",
                default=default_value(),
                tip=(
                    "Click to add a control point, drag to move it, "
                    "right-click to remove it."
                ),
            ),
        )

    def availability(self, document) -> Availability:
        return refuse_indexed_selection(document)

    def option_state(self, name: str, document=None) -> OptionState:
        """Alpha greyed on an indexed document, and the shown mode moved off
        it.

        **Both halves matter.** Greying the entry alone would leave the combo
        reading Alpha while the operation was about to run something else,
        which is the widget-that-lies failure `OptionState`'s own docstring
        singles out: the displayed value is the effective one, never the
        stored one.
        """
        value = self.option(name)
        if name != OPTION_NAME or document is None or document.palette is None:
            return OptionState(True, value)
        shown = dict(value)
        if shown.get("mode") == ALPHA_MODE:
            shown["mode"] = DEFAULT_MODE
        return OptionState(
            True,
            shown,
            disabled_choices=((ALPHA_MODE, ALPHA_ON_INDEXED_REASON),),
        )

    def _effective(self, values: dict[str, Any], document) -> dict:
        """The value this document will actually be edited with.

        Coerced here as well as in `option_state`, and that is not
        belt-and-braces. `OperationDialog` seeds its working copy from the
        operation's *stored* values and only overwrites a key when a field
        reports an edit, so accepting the dialog without touching the mode
        combo hands back a stored `alpha` that the widget never displayed.
        Reading the mode straight out of `values` would then run the one mode
        the document refuses.
        """
        option = self.find_option(OPTION_NAME)
        value = option.clamp(values.get(OPTION_NAME))
        if value["mode"] == ALPHA_MODE and document.palette is not None:
            value["mode"] = DEFAULT_MODE
        return value

    def preview_transform(self, values: dict[str, Any], document):
        """The colour transform, or None in Alpha mode.

        Built from the same `rgb_transform` call `apply` makes, so the
        preview and the commit cannot disagree about what a curve does.
        """
        value = self._effective(values, document)
        if value["mode"] == ALPHA_MODE:
            return None
        return rgb_transform(value["channels"], value["mode"], value["style"])

    def preview_alpha_transform(self, values: dict[str, Any], document):
        """The alpha transform in Alpha mode, or None in the colour modes.

        `apply` runs this same one, so the two cannot disagree. Never set on
        an indexed document, where `_effective` has already left Alpha mode.
        """
        value = self._effective(values, document)
        if value["mode"] != ALPHA_MODE:
            return None
        table = alpha_lut(value["channels"], value["style"])
        return lambda alpha: table[alpha]

    def apply(self, document, values) -> bool:
        """**No identity early-out here**, unlike Brightness/Contrast.

        The two apply functions below already compare their result against
        what was there and decline to record a no-op, so an early-out would
        buy one array comparison and cost the guarantee the mode tests rest
        on: that an identity curve runs the whole round trip and still comes
        back bit-identical.
        """
        alpha_transform = self.preview_alpha_transform(values, document)
        if alpha_transform is not None:
            return apply_alpha_transform(
                document, alpha_transform, description=DESCRIPTION
            )
        transform = self.preview_transform(values, document)
        return apply_rgb_transform(document, transform, description=DESCRIPTION)


__all__ = ["ALPHA_ON_INDEXED_REASON", "CurvesOperation", "default_value"]
