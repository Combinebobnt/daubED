"""The two view tools: Pan and Zoom.

**Neither tool does anything itself.** Each declares a `view_gesture` and the
canvas runs its own pan or zoom code for a press under it, the same code
middle-drag and the zooming wheel already run from any tool. A tool driving the view
would see only integer image coordinates, so a pan computed from them would
jump a whole image pixel per step when zoomed in, and it would be a second
pan implementation beside the middle-drag one.

So both have no options, record no history and are never live. They are
optional in the Tools panel (a setting shows them, off by default), because
middle-drag and Ctrl+wheel already pan and zoom without leaving the current
tool, and picking one of these is an ordinary tool switch that lands a
floating piece like any other.
"""

from __future__ import annotations

from daubed.tools.base import Tool, ToolContext


class PanTool(Tool):
    """Left-drag moves the view, as middle-drag does from any tool."""

    name = "pan"
    title = "Pan"
    view_gesture = "pan"
    footprint_follows_symmetry = False

    def cursor_at(self, ctx: ToolContext, x: int, y: int) -> str | None:
        return "grab"


class ZoomTool(Tool):
    """Click zooms in, right-click zooms out, a dragged box zooms to fit it."""

    name = "zoom"
    title = "Zoom"
    view_gesture = "zoom"
    footprint_follows_symmetry = False


#: The tool names the "show Pan and Zoom" setting governs.
VIEW_TOOL_NAMES = (PanTool.name, ZoomTool.name)
