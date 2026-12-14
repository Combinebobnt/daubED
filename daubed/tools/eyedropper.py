"""Colour/index picker tool.

**Samples the active layer, not the flattened image.** The active layer is
where the pencil writes, so picking and then drawing round-trips: the colour
that comes back is the one that was there. Sampling the composite is a real
second mode in Paint.NET (and a genuinely different answer
wherever a layer sits under another), so it is a mode to add if one is wanted
rather than a behaviour to guess at now.

**Records no history**, and that is not a rule being dodged. Picking changes
no document state at all: the drawing colour is not in the document until a
pixel is written, which is the same split that put the palette in the Palette
panel and the drawing colour in the Colours panel.

**Neither `locked` nor `visible` refuses.** Both exist to guard *writes*
(locked says do not change this, hidden says painting here would give no
feedback), and neither is a reason to refuse a read. A user who has locked a
reference layer specifically in order to pick colours off it is the ordinary
case, not an edge one.

**What it hands back is a palette index or an RGBA quad**, chosen the way
`paint_value` chooses, so the tool never learns which panel is listening. That
matters because the two are genuinely different widgets: an indexed document's
colour comes from the palette grid, and a truecolour one has no palette to
take it from at all.

**And which of the two slots to write, which is a flag beside the value rather
than a second callback**, for the same reason: two callbacks would be a choice
about where the value lands, and where it lands is exactly what this tool is
built not to know.

**After picking, it can hand the canvas back** to whichever tool was active
before it (Paint.NET's "Switch to previous tool"), off by default.
Asked for on release, once per gesture, and only when the gesture picked
something: a drag keeps sampling until the button comes up, and a press in
the overscroll margin picked nothing worth leaving for. Which tool that was
is the window's to know, so the tool asks through
`ctx.return_to_previous_tool` rather than naming one.
"""

from __future__ import annotations

import numpy as np

from daubed.core.geometry import Point, ring_pixel
from daubed.core.layer import PixelKind
from daubed.tools.base import MOD_SECONDARY, ChoiceOption, Tool, ToolContext

#: The `after_pick` values: stay on the Picker, or switch back.
AFTER_PICK_STAY = "stay"
AFTER_PICK_PREVIOUS = "previous"


class EyedropperTool(Tool):
    """Pick the colour under the pointer as the drawing colour."""

    name = "eyedropper"
    title = "Picker"

    #: The right button samples into the *secondary* slot, the mirror of what
    #: it paints with. Without it the second colour could only be filled by
    #: picking into the first and swapping, which is three gestures for one.
    wants_secondary_drag = True

    #: A pick reads one pixel and never mirrors or tiles, so the outline shows
    #: at the pointer alone.
    footprint_follows_symmetry = False

    def __init__(self) -> None:
        super().__init__()
        #: Whether the gesture in progress has picked anything yet.
        self._picked = False

    def options_schema(self) -> tuple[ChoiceOption, ...]:
        return (
            ChoiceOption(
                name="after_pick",
                label="After picking",
                choices=(
                    (AFTER_PICK_STAY, "Do not switch"),
                    (AFTER_PICK_PREVIOUS, "Switch to previous tool"),
                ),
                default=AFTER_PICK_STAY,
                tip="What happens when you let go after picking a colour: "
                "stay on the Picker, or go back to the tool you were using "
                "before it.",
            ),
        )

    def footprint(self, ctx: ToolContext) -> np.ndarray | None:
        """The one pixel a press here samples. The shape of a one-pixel
        Pencil's dab, so the canvas shows and hides the two at the same zoom."""
        return np.ones((1, 1), dtype=bool)

    def on_press(self, ctx: ToolContext, x: int, y: int, modifiers=0) -> None:
        self._picked = self._sample(ctx, x, y, modifiers)

    def on_move(self, ctx: ToolContext, x: int, y: int, modifiers=0) -> None:
        """Dragging keeps picking, which is how a user finds the colour they
        meant when the sprite is small and the pointer is one pixel wide."""
        if self._sample(ctx, x, y, modifiers):
            self._picked = True

    def on_release(self, ctx: ToolContext, x: int, y: int, modifiers=0) -> None:
        picked, self._picked = self._picked, False
        if picked and self.option("after_pick") == AFTER_PICK_PREVIOUS:
            ctx.return_to_previous_tool()

    def on_cancel(self, ctx: ToolContext) -> None:
        # An interrupted drag keeps what it picked but switches nowhere.
        self._picked = False

    @staticmethod
    def _sample(ctx: ToolContext, x: int, y: int, modifiers: int = 0) -> bool:
        """Pick the pixel at `x, y`; False when there is none to pick."""
        if not ctx.document.rect.contains(Point(x, y)):
            # The overscroll margin is real scene space, not an error, and
            # picks nothing. The ring of tile copies is the exception: it shows
            # real pixels again, so a press there picks the one it shows.
            wrapped = (
                ring_pixel(x, y, ctx.document.size, axes=ctx.ring_axes)
                if any(ctx.ring_axes)
                else None
            )
            if wrapped is None:
                return False
            x, y = wrapped
        secondary = bool(modifiers & MOD_SECONDARY)
        pixels = ctx.layer.pixels
        if ctx.document.kind is PixelKind.INDEX8:
            ctx.pick_value(int(pixels[y, x]), secondary)
        else:
            ctx.pick_value(tuple(int(channel) for channel in pixels[y, x]), secondary)
        return True
