"""Pencil tool: fixed one-pixel freehand drawing.

Size is constrained to 1 so switching to Pencil always reaches a single-pixel
line without changing another tool's settings. Larger dabs and soft edges
belong to Brush. Tip and Spacing stay available; every tip has the same
one-pixel mask here. Pixel-perfect, off by default, drops the corner pixel
wherever the stroke turns in an L (`stroke.py` has the rule). Both tools share
the stroke machinery in `stroke.py`.

`MAX_SIZE`, `MAX_SPACING`, `dab_mask`, `disc_mask` and `line_points` are
re-exported from there for existing shared hard-dab consumers. `MAX_SIZE` is
the shared stroke limit, not Pencil's fixed size.
"""

from __future__ import annotations

from daubed.tools.base import BoolOption, ChoiceOption, IntOption, OptionState
from daubed.tools.stroke import (
    MAX_SIZE,
    MAX_SPACING,
    StrokeTool,
    dab_mask,
    disc_mask,
    line_points,
    tip_option,
)

__all__ = [
    "MAX_SIZE",
    "MAX_SPACING",
    "PencilTool",
    "dab_mask",
    "disc_mask",
    "line_points",
]

FIXED_SIZE_REASON = "Pencil is always 1 px. Use Brush for larger strokes."

#: The shared Tip text describes sizes the Pencil cannot reach.
PENCIL_TIP_TIP = (
    "The dab's shape. At the Pencil's fixed 1 px every shape paints the "
    "same single pixel."
)


class PencilTool(StrokeTool):
    """Freehand single-pixel drawing on either kind of document, optionally
    pixel-perfect."""

    name = "pencil"
    title = "Pencil"
    history_description = "Pencil"

    #: The right button paints the secondary value. Opted into per tool rather
    #: than granted to every `StrokeTool`, which is the arrangement the flag
    #: itself describes: a tool that has a use for the button says so.
    wants_secondary_drag = True

    def options_schema(self) -> tuple[IntOption | ChoiceOption | BoolOption, ...]:
        return (
            IntOption(
                name="size",
                label="Size",
                minimum=1,
                maximum=1,
                default=1,
                suffix=" px",
                tip=FIXED_SIZE_REASON,
            ),
            tip_option(PENCIL_TIP_TIP),
            IntOption(
                name="spacing",
                label="Spacing",
                minimum=1,
                maximum=MAX_SPACING,
                default=1,
                suffix=" px",
                tip="Distance between dabs along the stroke. 1 is continuous.",
            ),
            BoolOption(
                name="pixel_perfect",
                label="Pixel-perfect",
                default=False,
                tip="Drops the corner pixel where a one-pixel stroke turns, so "
                "freehand lines step diagonally instead of in L shapes. Has its "
                "effect at Spacing 1.",
            ),
        )

    def _pixel_perfect(self) -> bool:
        return bool(self.option("pixel_perfect"))

    def option_state(self, name: str, document=None) -> OptionState:
        if name == "size":
            return OptionState(enabled=False, value=1, reason=FIXED_SIZE_REASON)
        return super().option_state(name, document)
