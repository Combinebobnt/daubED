"""Canvas tools: pencil, brush, eraser, fill, recolour, shapes, line/curve,
text, gradient, eyedropper, clone stamp, smudge, effect brush, smart fill
brush, liquify, the four selection tools, the two that move, the spray
can, the optional Pan and Zoom, and the offsets crosshair the
sprite-offset dialog drives.

`TOOL_CLASSES` is the registry of the ones that exist. It lives here rather
than in either of its two consumers because there are exactly two, they are in
different packages, and while there was one tool they agreed by luck: the
window mapped a name to a class in a dict of its own, and the Tools panel
enabled a tuple of names of its own, each claiming to be the single list. The
failure mode of that drifting is a row the user can click that installs
nothing, because the window's lookup returns early on a name it does not know.

**The list is held by a `core.registry.Registry` rather than by a dict
literal, and `TOOL_CLASSES` is that container's read-only view.** A plain dict
is a list anything can write into quietly, and the tools registered below are
the ones this program ships and its suite covers as exact equalities. The
container draws that line: everything registered before `seal_builtins()` is a
builtin, nothing registered later can take a name one of them already answers
to, and the view keeps every existing consumer's `TOOL_CLASSES.items()`
working unchanged while refusing a write.

**The container instance belongs to this module rather than to
`core.registry`.** A module-level singleton there would be registered into a
second time the moment anything re-imported this package, which the
headless-import guard does deliberately, and the second pass would raise on
the first name it had already seen.

Qt-free, like the tools themselves: the panel imports this, not the other way
round.
"""

from typing import Any, Mapping

from daubed.core.registry import Registry, ShadowedNameError
from daubed.tools.base import (
    ChoiceOption,
    IntOption,
    OptionState,
    Tool,
    ToolContext,
    ToolOption,
)
from daubed.tools.brush import BrushTool
from daubed.tools.clone import CloneTool
from daubed.tools.effect_brush import EffectBrushTool
from daubed.tools.eraser import EraserTool
from daubed.tools.eyedropper import EyedropperTool
from daubed.tools.fill import FillTool
from daubed.tools.gradient import GradientTool
from daubed.tools.line import LineTool
from daubed.tools.liquify import LiquifyTool
from daubed.tools.move import MoveTool
from daubed.tools.offsets import OffsetsTool
from daubed.tools.pencil import PencilTool
from daubed.tools.recolour import RecolourTool
from daubed.tools.select import (
    EllipseSelectTool,
    LassoSelectTool,
    RectSelectTool,
    WandSelectTool,
)
from daubed.tools.select_bounds import MoveBoundsTool
from daubed.tools.shapes import ShapesTool
from daubed.tools.smart_fill_brush import SmartFillBrushTool
from daubed.tools.smudge import SmudgeTool
from daubed.tools.spray import SprayTool
from daubed.tools.text import TextTool
from daubed.tools.view import PanTool, ZoomTool


class IncompleteToolError(ValueError):
    """A tool arriving after the seal did not bring what a panel row needs.

    Refused at registration rather than papered over with a placeholder,
    because a placeholder is a description nobody wrote: the Tools panel's
    convention is that every button says what it does and a greyed one says
    what it is waiting for, and a generic string satisfies that convention
    without meeting it. The same reasoning makes every codec implement all
    four of its members: an optional one lets an implementation claim a
    guarantee by leaving it out.
    """


class ToolRegistry(Registry):
    """`Registry`, plus the contract a tool filed after the seal must meet.

    **Here rather than in the container**, which files entries for more than
    one kind of thing and inspects nothing about them but their name. What a
    tool additionally owes is a label and a status tip, and that is a fact
    about this tier alone.

    **The check is on the addon tier only.** The twenty-four builtins carry their
    label and tip in the Tools panel's row table, written and reviewed
    alongside the rest of that panel's prose, and moving all their strings
    onto the classes to make the rule uniform buys no capability. So a tip has
    two homes, which is a known wart rather than an oversight.

    **A late tool also may not take a name the keybind table reserves**
    (`size-increase`, `size-decrease`): its generated `tool-<name>` row would
    repeat a fixed row's id. Refused as a shadowing, since the name is
    already answered, by a command rather than by a tool. The table is
    imported inside the check, the same way it imports this registry, so this
    package stays importable without it.
    """

    def register(self, entry: Any) -> None:
        name = getattr(entry, "name", None)
        if self.sealed and isinstance(name, str) and name:
            from daubed.ui.command_registry import reserved_tool_names

            if name in reserved_tool_names():
                raise ShadowedNameError(
                    f"tool name {name!r} is reserved, so {entry!r} may not take "
                    f"it: its keybind row would be 'tool-{name}', which is "
                    f"already a fixed command's id"
                )
            missing = [
                member
                for member in ("title", "status_tip")
                if not str(getattr(entry, member, "") or "").strip()
            ]
            if missing:
                raise IncompleteToolError(
                    f"tool {name!r} may not be registered without a non-empty "
                    f"{' and '.join(missing)}: a tool this program did not "
                    f"ship has no panel row to carry one"
                )
        super().register(entry)


#: The container the tools are filed in. Reached directly for the questions
#: the name-to-class view cannot answer: which tier a name belongs to, and
#: what the registry's generation is.
TOOL_REGISTRY = ToolRegistry("tool")

# The order of these calls is the order the tools are offered in, which both
# the view and `names()` preserve. The Tools panel's own row list carries the
# ones that are not built yet, with the reason each is waiting.
TOOL_REGISTRY.register(PencilTool)
TOOL_REGISTRY.register(BrushTool)
TOOL_REGISTRY.register(EraserTool)
TOOL_REGISTRY.register(FillTool)
TOOL_REGISTRY.register(RecolourTool)
TOOL_REGISTRY.register(ShapesTool)
TOOL_REGISTRY.register(LineTool)
TOOL_REGISTRY.register(TextTool)
TOOL_REGISTRY.register(GradientTool)
TOOL_REGISTRY.register(EyedropperTool)
TOOL_REGISTRY.register(CloneTool)
TOOL_REGISTRY.register(SmudgeTool)
TOOL_REGISTRY.register(EffectBrushTool)
TOOL_REGISTRY.register(SmartFillBrushTool)
TOOL_REGISTRY.register(LiquifyTool)
TOOL_REGISTRY.register(RectSelectTool)
TOOL_REGISTRY.register(EllipseSelectTool)
TOOL_REGISTRY.register(LassoSelectTool)
TOOL_REGISTRY.register(WandSelectTool)
TOOL_REGISTRY.register(MoveTool)
TOOL_REGISTRY.register(MoveBoundsTool)
TOOL_REGISTRY.register(SprayTool)
TOOL_REGISTRY.register(PanTool)
TOOL_REGISTRY.register(ZoomTool)
TOOL_REGISTRY.seal_builtins()

#: `Tool.name` -> the class implementing it, as a read-only live view over the
#: container above. Read-only because writing through it would be registering
#: a tool without the name check, and live rather than a snapshot so a
#: consumer holding it keeps seeing the truth.
TOOL_CLASSES: Mapping[str, type[Tool]] = TOOL_REGISTRY.entries()

#: `OffsetsTool` is deliberately absent from the registry above and still
#: exported below. It is a real tool with a real drag, but it is not a *peer*
#: tool: the sprite-offset dialog installs its own instance while it is open,
#: so there is no panel row to pick and no keybind row to generate. Putting it
#: back would give it both, and the panel row would install a tool the dialog
#: is meanwhile driving.

__all__ = [
    "TOOL_CLASSES",
    "TOOL_REGISTRY",
    "BrushTool",
    "ChoiceOption",
    "CloneTool",
    "EffectBrushTool",
    "EllipseSelectTool",
    "EraserTool",
    "EyedropperTool",
    "FillTool",
    "GradientTool",
    "IncompleteToolError",
    "IntOption",
    "LassoSelectTool",
    "LineTool",
    "LiquifyTool",
    "MoveBoundsTool",
    "MoveTool",
    "OffsetsTool",
    "OptionState",
    "PanTool",
    "PencilTool",
    "RecolourTool",
    "RectSelectTool",
    "ShapesTool",
    "SmartFillBrushTool",
    "SmudgeTool",
    "SprayTool",
    "TextTool",
    "Tool",
    "ToolContext",
    "ToolOption",
    "ToolRegistry",
    "WandSelectTool",
    "ZoomTool",
]
