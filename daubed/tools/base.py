"""Shared tool interface: pointer-event handlers, plus the options schema.

**The options schema lives in `core/options.py` and is re-exported here.**
Holding one value per declared parameter is not a tool idea, so the data
classes and the `OptionHolder` mixin sit with the rest of the Qt-free model
where something that is not a tool can hold options without inheriting fifteen
pointer handlers. They are re-exported under the names they have always had,
and they are the same objects rather than copies: a second `IntOption` would
compare unequal to the first and every schema check in the options strip would
start answering a different question, silently. A test pins the identity.

**Deliberately small, and deliberately derived from one tool.** Pinning a tool
abstraction on tools that do not exist yet is how it ends up wrong; the
protocol below started as exactly what a pencil needs and nothing else, and
grew a callback at a time as a tool actually needed one. The `commit`/`is_live`
pair was the one thing reserved ahead of a caller, on the grounds that
live-until-finish is a history-model decision rather than a tool one, and it
was reserved in the wrong shape, as a class flag rather than as a question
about pending content. Moving pixels is what needed it and what corrected it.

**Qt-free, like `core/`.** Tools take integer *image* coordinates and an opaque
modifier value, and reach the display only through `ToolContext.invalidate`.
That keeps them testable without a QApplication, and it means a tool can never
accidentally depend on which widget is showing the document.

**Coordinates may be outside the document.** The canvas has an overscroll
margin, so a press in it legitimately produces negative coordinates. Clamping
is each tool's job, at the point it writes a pixel. Refusing the event
outright would break the ordinary gesture of starting a drag off-image and
pulling it in.
"""

from __future__ import annotations

import contextlib
from abc import ABC
from dataclasses import dataclass, field
from typing import Callable, ContextManager

import numpy as np

from daubed.core.availability import Availability
from daubed.core.document import Document
from daubed.core.geometry import NO_SYMMETRY, Rect, Symmetry
from daubed.core.layer import Layer, PixelKind, layer_refusal
from daubed.core.options import (
    BoolOption,
    ChoiceOption,
    ColourOption,
    IndexOption,
    IntOption,
    Option,
    OptionHolder,
    OptionState,
)
from daubed.core.progress import NULL_PROGRESS, Progress
from daubed.core.transform import PointF

#: Pointer modifiers, as flags a tool can read without knowing Qt exists.
#:
#: **Declared here rather than by copying Qt's own integer constants**, which
#: would work and is the wrong answer: it couples a Qt-free package to Qt's
#: numbering silently, so a change on either side becomes a wrong modifier
#: rather than an import error. `ui/canvas_widget.py` translates at the four
#: dispatch sites: one translation, in one place, and a tool stays drivable
#: from a test with a plain integer.
MOD_SHIFT = 1
MOD_CTRL = 2
MOD_ALT = 4

#: The *secondary* pointer button drove this event, rather than the primary one.
#:
#: A button among the modifiers because that is what it is to a tool: another
#: fact about the pointer that changes what the same coordinates mean, carried
#: on the parameter that already exists for exactly that. Giving it a parameter
#: of its own would change every handler's signature in every tool to describe
#: something all but one of them ignores.
MOD_SECONDARY = 8

#: Move, tick and release after the desktop drag distance in screen pixels.
#: Latched for the stroke once reached, never set on press.
MOD_DRAGGED = 16

#: The user's bound Constrain key is held (Shift by default): square a shape
#: or selection, snap a line's angle, keep a resize's proportions. Set beside
#: that key's own flag, never in place of it, and read live on every event
#: rather than latched at press, so it can be pressed or let go mid-drag.
MOD_CONSTRAIN = 32


#: Either kind of option, under the name every tool module already uses.
#: The same object as `Option`, never a copy: a second union would compare
#: unequal to the first and every schema check in the options strip would
#: start answering a different question, silently. A test pins the identity.
ToolOption = Option


@dataclass(frozen=True)
class Handles:
    """A tool's in-progress control points, drawn as chrome by the canvas.

    Not document state: a live tool's own mid-gesture geometry reaches the
    display only through this, never by the canvas reading the tool.

    `points` are drawn as squares, except those also in `corners`, drawn as
    diamonds (a Line's straight nodes). `controls` are drawn as smaller
    circles (a Line's Bezier handles). A leash runs between two of `points`
    or from a point to a control, so the canvas grows its bounding rect by
    both. The last two default empty, which is every tool whose handles are
    only points.
    """

    points: tuple[tuple[int, int], ...]
    leashes: tuple[tuple[tuple[int, int], tuple[int, int]], ...]
    controls: tuple[tuple[int, int], ...] = ()
    corners: tuple[tuple[int, int], ...] = ()


@dataclass
class ToolContext:
    """Everything a tool is allowed to see, and the one way it reaches display.

    The colour arrives as both a palette index and an RGBA tuple, and
    `paint_value` picks whichever the document can hold. A tool then branches
    only on *how to write* a value, never on where the value came from, which
    matters because the two sources are different widgets: an indexed document
    takes its colour from the palette grid, and a truecolour one has no palette
    to take it from at all.
    """

    document: Document
    #: Called as `invalidate(rect, layer)`. The layer is what the compositor
    #: needs to keep the narrow rect instead of recompositing the document.
    invalidate: Callable[[Rect, Layer | None], None] = field(
        default=lambda rect, layer: None
    )
    palette_index: int = 0
    primary_color: tuple[int, int, int, int] = (0, 0, 0, 255)
    #: The other drawing value, in both representations, for the same reason
    #: the primary arrives in both: which one is real is the document's
    #: business, not the caller's. Reached with `MOD_SECONDARY`.
    secondary_index: int = 0
    secondary_color: tuple[int, int, int, int] = (255, 255, 255, 255)
    #: Show an uncommitted selection, a rubber band mid-drag. Cleared with
    #: None. `hide_existing=True` suppresses the committed selection during
    #: a Replace gesture, including an empty band; a plain None restores it.
    #:
    #: **A band in progress is not document state**, so it must not be written
    #: into the document: an unrecorded document edit is exactly what the
    #: commands rule forbids, and it would put a step in the undo stack for
    #: every mouse-move. Nor can the canvas reach into the tool for its private
    #: state. That is the same coupling in the other direction, and it would
    #: make the tool untestable without a widget. So a preview travels the way
    #: pixels already do: through a callback the window installs.
    show_selection_preview: Callable[..., None] = field(
        default=lambda selection, *, hide_existing=False: None
    )
    #: Show pixels that are floating rather than in a layer: a piece being
    #: moved, or a paste that has not landed. Cleared with None.
    #:
    #: `show_selection_preview`'s sibling, and here for exactly the same
    #: reason: floating pixels are not document state, so writing them into a
    #: layer would be an unrecorded edit, and having the canvas reach into the
    #: tool for them would make the tool untestable without a widget. The one
    #: difference is what travels (a `core.clipboard.PixelBlock` rather than
    #: a `Selection`), which is why it is a second callback and not a second
    #: caller of the first.
    show_floating_preview: Callable[[object], None] = field(
        default=lambda block: None
    )
    #: Show a sprite offset being dragged, before it is recorded. Cleared with
    #: None, at which point the display falls back to the document's own.
    #:
    #: The third of these, and the reason there are three rather than one
    #: general "preview" is that each carries a different kind of value and the
    #: display does something different with each. What they share is the rule:
    #: an uncommitted state reaches the screen through a callback the window
    #: installs, never by being written into the document per mouse-move.
    show_offset_preview: Callable[[object], None] = field(
        default=lambda point: None
    )
    #: Show the handle frame around a selection being moved, resized or
    #: rotated. Cleared with None. Carries a `core.transform.Quad`.
    #:
    #: The fourth of these, and it earns a callback of its own on the same
    #: grounds as the third: a frame is neither a `Selection` nor a block of
    #: pixels, and the display does something different with it: it is drawn
    #: at a fixed *screen* size, outside the document's own extent, and it is
    #: not clipped to the image the way the band it accompanies is. What it
    #: shares with its siblings is the rule: an uncommitted state reaches the
    #: screen through a callback the window installs, never by the canvas
    #: reading the tool.
    show_transform_frame: Callable[[object], None] = field(default=lambda quad: None)
    #: Whether the band this tool is previewing marks pixels it is *carrying*,
    #: as opposed to a region it is merely outlining. Cleared with False.
    #:
    #: **A fact about the tool's content, not an instruction about drawing.**
    #: `cursor_at` sets the precedent: a tool says what something means and the
    #: view decides what that looks like. What the view currently does with this
    #: is drop the selection wash, on the grounds that the wash exists to answer
    #: "which side of this line is selected" and content in hand answers that
    #: by itself, but that is the view's reasoning to change, not the tool's.
    #:
    #: True *before* the pixels are lifted as well as after, which is the whole
    #: reason it cannot be derived from the floating block the view already
    #: holds: a Move tool standing ready over a selection is carrying it in
    #: every sense the user can see, and is indistinguishable from a bounds
    #: frame at rest by any other state the view has.
    show_pixels_in_hand: Callable[[bool], None] = field(default=lambda carrying: None)
    #: Show where a copying tool is sampling from, as a `core.geometry.Point`.
    #: Cleared with None.
    #:
    #: **Not a second caller of `show_offset_preview`**, though both carry a
    #: point: that one draws nothing unless the window has pushed a sprite
    #: origin, which it does only while the offsets editor is open, so a mark
    #: any ordinary tool can raise needs a slot with no such gate. The display
    #: also draws a different shape here, so the two cannot be mistaken for
    #: each other if both are ever up at once. The rule is the siblings' own:
    #: an uncommitted state reaches the screen through a callback the window
    #: installs, never by the canvas reading the tool.
    show_clone_source: Callable[[object], None] = field(default=lambda point: None)
    #: Show a tool's in-progress control points and the leash lines between
    #: them, drawn as chrome by the canvas. Cleared with None.
    #:
    #: The sixth of these, generalised beyond a single two-point line so one
    #: callback serves any handle count: `Handles.points` is drawn as a
    #: screen-sized square per point, `Handles.leashes` as a line between two
    #: of them. Which point a drag is moving is the tool's own state, never
    #: part of the payload, for the rule every sibling here shares: an
    #: uncommitted state reaches the screen through a callback the window
    #: installs, never by the canvas reading the tool.
    show_handles: Callable[[object], None] = field(default=lambda handles: None)
    #: The eyedropper's write-back, mirroring `value_for`'s read. Takes a
    #: palette index on an indexed document and an RGBA 4-tuple otherwise, so
    #: a tool branches on what the document holds rather than on which panel
    #: happens to be listening, plus which of the two slots to write.
    #:
    #: The slot is a parameter rather than a second callback because it is the
    #: same write to the same pair; a tool that had to pick between two
    #: callbacks would be branching on where the value goes, which is the one
    #: thing this seam exists to keep it from knowing.
    pick_value: Callable[[object, bool], None] = field(
        default=lambda value, secondary=False: None
    )
    #: Ask the window to put back the tool that was active before this one:
    #: the Picker's "Switch to previous tool" after a pick. The window owns
    #: which tool that was and does the switch, after the event that asked
    #: has finished, so a tool never reaches into the window to change itself.
    return_to_previous_tool: Callable[[], None] = field(default=lambda: None)
    #: Show the typing caret and selection of text being typed on the canvas,
    #: a `tools.text_edit.TextCaret` in image coordinates. Cleared with None.
    #:
    #: The seventh of these, for the rule they all share: an uncommitted
    #: state reaches the screen through a callback the window installs, never
    #: by the canvas reading the tool. How the caret looks (its width on
    #: screen, its blink, hiding while the canvas has no focus) is the view's.
    show_text_caret: Callable[[object], None] = field(default=lambda caret: None)
    #: Put text on the system clipboard: a Copy or Cut of typed text. Text
    #: only; the window does the Qt work, as `pick_value`'s write does.
    copy_text: Callable[[str], None] = field(default=lambda text: None)
    #: Say one sentence in the status bar: why a press or a commit was
    #: refused. Text only; the window decides how long it stays up.
    #:
    #: A refusal is not document state, so it reaches the window the way every
    #: preview above does, through a callback the window installs. Without it a
    #: refused press on a locked layer looks exactly like a broken tool.
    show_status: Callable[[str], None] = field(default=lambda text: None)
    #: Keep one line in the status bar for as long as the tool holds
    #: something, saying how to land or drop it; `""` takes it down.
    #:
    #: Not `show_status`: that is a refusal on a timer, where this stands
    #: until withdrawn. The window shows it whenever the bar is otherwise
    #: empty, so a refusal or a hovered menu tip passes over it rather than
    #: wiping it.
    show_hint: Callable[[str], None] = field(default=lambda text: None)
    #: Show a progress bar titled `title` for a render too slow to pass
    #: unseen: a context manager yielding the `Progress` it reports through.
    #: By default the bar has no Cancel, so `report` never raises
    #: `Cancelled`; with `cancellable=True` it has one, and `report` raises
    #: `Cancelled` once it is pressed, so the caller must be able to unwind.
    #:
    #: A bar is window chrome, not document state, so it reaches the window
    #: the way `show_status` does: the tool says what it is doing and the
    #: window does the Qt work. The default reports to nobody, so a context
    #: built without it renders exactly as it always did.
    open_progress: Callable[..., ContextManager[Progress]] = field(
        default=lambda title, cancellable=False: contextlib.nullcontext(NULL_PROGRESS)
    )
    #: Screen pixels per image pixel, as the view is currently showing them:
    #: 8.0 at 800%, so a length in screen pixels divides by it.
    #:
    #: The one piece of *view* state a tool is allowed, and it is here for the
    #: offset crosshair: a handle that stays the same size on screen at every
    #: zoom cannot hit-test in image coordinates without knowing what a screen
    #: pixel is worth. Everything else a tool sees is document state.
    scale: float = 1.0
    #: The exact pointer position the integer `x, y` of a press, move or
    #: release were floored from, in image coordinates. `None` when the context
    #: was not built by a pointer event (Paste, a menu command).
    #:
    #: `scale`'s companion, for the same class of problem: past about 10x a
    #: screen-sized stalk is under one image pixel long, so a tool given only
    #: whole pixels cannot tell the rotation grip from the top handle. The frame
    #: tools hit-test and rotate from this; everything else keeps the integers.
    pointer: PointF | None = None
    #: How a tool mirrors and tiles what it paints. Window state, not
    #: document state. A stroke tool latches it at the press; Shapes,
    #: Line/Curve, Text and Gradient write nothing until their commit, so they
    #: read it from every event's context instead. Defaulted so a context
    #: built without it paints exactly as it always did.
    symmetry: Symmetry = NO_SYMMETRY
    #: `(horizontal, vertical)`: which ways the canvas's ring of tile copies
    #: extends, neither while none shows. The eyedropper and the Clone Stamp's
    #: Ctrl+click read it so a press on a copy picks the pixel shown there.
    #: Display state, not document state: the ring is the canvas's, so the
    #: window passes it in, the same direction as `symmetry`.
    ring_axes: tuple[bool, bool] = (False, False)
    #: What the Constrain key on a selection or moved-piece resize handle keeps, a value
    #: of `frame.SHIFT_ASPECT_OPTION`. An app-wide preference, so the window
    #: passes it in like `symmetry`; `None` is that option's own default.
    shift_aspect: str | None = None
    #: The window's instance of the operation called `name` and its current
    #: values, as `(operation, values)`, or None for a name it does not know.
    #: Window state, passed in like `symmetry`: the values are the ones the
    #: operation's menu item would apply, so a tool painting an operation's
    #: result holds no second copy of them. The default knows no operation,
    #: and such a tool then builds its own at the schema defaults.
    operation_values: Callable[[str], tuple[object, dict] | None] = field(
        default=lambda name: None
    )

    @property
    def layer(self) -> Layer:
        return self.document.active_layer

    @property
    def layer_index(self) -> int:
        return self.document.active_index

    @property
    def paint_value(self):
        """A palette index on an indexed document, an RGBA 4-tuple otherwise."""
        if self.document.kind is PixelKind.INDEX8:
            return self.palette_index
        return self.primary_color

    @property
    def secondary_value(self):
        """`paint_value`'s other half, chosen the same way."""
        if self.document.kind is PixelKind.INDEX8:
            return self.secondary_index
        return self.secondary_color

    def value_for(self, modifiers: int):
        """Which of the two to write, given the modifiers of this event.

        **Here rather than in each tool**, so that the class docstring's rule
        survives the secondary button: a tool passes on what it was handed and
        still branches only on how to write a value, never on which of the four
        fields above it came from. A tool testing `MOD_SECONDARY` itself would
        be four call sites that have to agree about a question with one answer.
        """
        return self.secondary_value if modifiers & MOD_SECONDARY else self.paint_value

    def can_paint(self, layer: Layer | None = None) -> tuple[bool, str]:
        """Whether `layer` (the active one by default) accepts pixels, and
        why not if it does not.

        An explicit layer is already a target, even if it happens to be the
        active group's representative. Both choices respect inherited flags.
        """
        reason = layer_refusal(
            self.layer if layer is None else layer, self.document,
            check_active_group=layer is None,
        )
        return not reason, reason

    def refuses_commit_to(self, layer_uid: int | None) -> bool:
        """Whether the layer a live tool latched has been locked or hidden
        since its press, so its pending content must not land there.

        False for a layer that is gone: every commit already drops its content
        for that case on its own.
        """
        return bool(self._latched_refusal(layer_uid))

    def check_paint(self, layer: Layer | None = None) -> bool:
        """`can_paint`, saying the reason through `show_status` on a refusal.

        What a press asks. The pure query stays separate so that something
        merely deciding whether to offer an action can ask without speaking.
        """
        ok, reason = self.can_paint(layer)
        if not ok:
            self.show_status(reason)
        return ok

    def check_commit_to(self, layer_uid: int | None) -> bool:
        """Whether a live tool's commit may land, saying why not through
        `show_status` when it may not. `refuses_commit_to`, inverted and
        speaking.

        The wording names no tool: this context does not know which one is
        asking, and "Not applied" reads correctly for all of them.
        """
        reason = self._latched_refusal(layer_uid)
        if reason:
            self.show_status(f"Not applied: {reason}")
        return not reason

    def check_latched(self, layer_uid: int | None) -> bool:
        """Whether a live tool may keep editing the layer it latched, saying
        why not through `show_status` in a fresh press's own words.

        What a press or nudge on a live tool asks, rather than `check_paint`:
        the active layer may have changed since the latch, and the latched one
        is where any edit lands. True for `None` and for a layer that is gone,
        as `refuses_commit_to` is.
        """
        reason = self._latched_refusal(layer_uid)
        if reason:
            self.show_status(reason)
        return not reason

    def _latched_refusal(self, layer_uid: int | None) -> str:
        if layer_uid is None:
            return ""
        index = self.document.layer_index_by_uid(layer_uid)
        if index is None:
            return ""
        return layer_refusal(self.document.layers[index], self.document, check_active_group=False)


class Tool(OptionHolder, ABC):
    """One canvas tool. Every handler is optional; the base does nothing.

    `options_schema`, `option`, `option_state` and `set_option` come from
    `OptionHolder` and behave exactly as they did when they were written out
    here: a tool overrides the schema and, where the document constrains a
    value, the state.
    """

    #: Stable identifier, used for settings keys and the Tools panel.
    name = "tool"

    #: Human label.
    title = "Tool"

    #: One sentence saying what this tool does, shown on the panel button and
    #: in the status bar.
    #:
    #: **Empty here, and empty is refused for a tool registered after the
    #: builtin seal.** The twenty-four tools this program ships carry their tips in
    #: the Tools panel's own row table, where the wording is written and
    #: reviewed alongside the rest of the panel's prose; a tool arriving at
    #: runtime has no row there to carry one, so it has to bring its own. The
    #: alternative, defaulting to a placeholder, would let a tool claim a
    #: description by omission and put an unexplained greyed button in a panel
    #: whose whole convention is that a control says why it is greyed. So the
    #: registry refuses the registration instead, the same way every codec has
    #: to implement all four of its members rather than inheriting a
    #: guarantee it never made.
    status_tip = ""

    #: Command ids (`ui/command_registry.py`) the options strip shows as
    #: buttons after this tool's options. Ids, not callables: the window owns
    #: the action, so the button, its menu row and its key share one state.
    strip_commands: tuple[str, ...] = ()

    @classmethod
    def availability(cls, document) -> Availability:
        """Whether this tool can act on `document` right now, and why not.

        A classmethod, unlike `option_state`, because it is a fact about the
        tool *kind* rather than about an instance's options, and the Tools
        panel needs the answer to enable or grey a row before building one.
        The default says yes unconditionally, which is every tool with no
        document-shaped precondition: the Eraser is the first exception,
        refusing an indexed document whose palette has no transparent index.
        """
        return Availability(True)

    #: Whether this tool is **holding content right now** that only an explicit
    #: commit will land: a piece being moved, a paste that has not settled.
    #:
    #: **A live question, not a capability flag**, and the distinction is what
    #: every commit path actually needs: "can this tool ever stay live" cannot
    #: tell the canvas whether there is anything outstanding to land. A tool
    #: that is never live leaves this class attribute alone; one that can be
    #: overrides it with a property. False here means "nothing outstanding",
    #: which is true of a tool with no such state at all.
    #:
    #: The canvas reads it to decide whether a focus loss, a tool switch or an
    #: Enter should commit rather than cancel. It is deliberately not the
    #: tool's private drag state under another name: it answers one yes/no
    #: question about whether an edit is pending, which is protocol.
    is_live = False

    #: Whether this tool is **waiting for input with nothing landable yet**:
    #: the Text tool's typing placement while it holds no visible character.
    #:
    #: **Not a kind of `is_live`**: there is nothing a commit would land, so
    #: every commit path must keep ignoring it. It exists for the one canvas
    #: path that has to tell it apart from an ordinary stroke, a focus loss:
    #: a placement waiting for the first key is not a stroke cut short, and
    #: clicking an option before typing must not end it. Since it holds
    #: nothing, it never blocks anything either: Escape, a tool switch, a
    #: document swap and any operation end it rather than being refused.
    is_awaiting_input = False

    #: Whether this tool is **taking typed keys right now**: the canvas claims
    #: printable keys and the editing keys (Return, Backspace, the arrows, the
    #: clipboard keys) before any shortcut sees them, and hands each to
    #: `on_text_edit`. A live question, like `is_live`, since the same tool
    #: types and then stops typing; False is every tool that never types.
    wants_text_input = False

    @property
    def has_uncommitted_change(self) -> bool:
        """Whether cancelling *right now* would actually discard something.

        **Not the same question as `is_live`, though every tool but one
        answers both the same way.** A floating piece or an unsettled paste
        is always something a cancel would lose, so for those `is_live`
        already is the answer and this default of returning it is correct.
        `MoveBoundsTool` is the exception: its frame is deliberately live at
        rest too, to keep an arrow key nudging before the first drag (see its
        module docstring), so it overrides this to tell that resting state
        apart from a drag genuinely in flight.
        """
        return self.is_live

    #: Whether a drag with the *secondary* pointer button should reach this
    #: tool at all, arriving with `MOD_SECONDARY` set.
    #:
    #: **A genuine capability, unlike `is_live` above**, and the distinction is
    #: worth stating because that one was corrected away from being a flag: this
    #: asks "can this tool ever want the button", which is fixed for the life of
    #: the class and is exactly what the canvas needs to know *before* deciding
    #: whether a right-press begins a stroke.
    #:
    #: The default stays False because the button does not mean one thing: the
    #: two frame tools rotate what they are holding with it, the colour tools
    #: reach the secondary value, and the selections have no use for it at all.
    #: There is no behaviour to hand a tool that has not said which it wants.
    wants_secondary_drag = False

    #: A view gesture the canvas performs for this tool's presses instead of
    #: calling its handlers: `"pan"` or `"zoom"`, or None for every content
    #: tool. A capability fixed for the class, like `wants_secondary_drag`, so
    #: reading it is not the canvas reading the tool's state. The two view
    #: tools carry it so that their pan and zoom are the canvas's own, the code
    #: middle-drag and the wheel already run, rather than a second
    #: implementation working from whole image pixels.
    view_gesture: str | None = None

    #: Whether landing this tool's content also means the user is finished
    #: with the selection it was drawn inside.
    #:
    #: True for a tool that carries a region (Move, Move Bounds, Paste):
    #: landing it really is a second, separate thing happening, worth its own
    #: undo step. False is for a tool that merely draws inside a selection
    #: without carrying it, where Enter should land the content and leave the
    #: region alone for a second gesture in the same place.
    deselects_on_commit = True

    #: Milliseconds between ticks while a stroke is held, or 0 for no tick at
    #: all. A static declaration the canvas reads, the same category as
    #: `wants_secondary_drag` above, not the forbidden "canvas reads the
    #: tool's in-progress state": this names a capability, not content.
    #:
    #: **Reserved ahead of a caller, which `Tool`'s own module docstring warns
    #: against, but the Spray tool is that caller**: a stroke tool that keeps
    #: painting while the pointer is held still needs a clock, since `on_move`
    #: alone never fires without the pointer moving.
    tick_interval_ms = 0

    def on_press(self, ctx: ToolContext, x: int, y: int, modifiers=0) -> None:
        """Pointer down at image coordinates (x, y), which may be off-image."""

    def on_move(self, ctx: ToolContext, x: int, y: int, modifiers=0) -> None:
        """Pointer moved with the button held."""

    def on_tick(self, ctx: ToolContext, x: int, y: int, modifiers=0) -> None:
        """Fired every `tick_interval_ms` while a stroke with a ticking tool
        is held, at the last position and modifiers `on_move` recorded.

        No-op by default, the same as every other handler here: a tool with
        `tick_interval_ms == 0` never has this called.
        """

    def on_modifiers_changed(self, ctx: ToolContext, x: int, y: int, modifiers=0) -> None:
        """Only the keyboard modifiers changed mid-stroke; (x, y) is the last
        pointer position.

        No-op by default, so opting in is per tool: a brush answering this
        with its `on_move` would paint a second dab at the same point. A tool
        whose drag geometry reads `MOD_CONSTRAIN` answers it with `on_move`.
        """

    def on_hover(self, ctx: ToolContext, x: int, y: int) -> None:
        """The pointer is over image coordinates (x, y) with no stroke held:
        it moved there, or the image moved under it (a scroll, a zoom, this
        tool being picked).

        **For a tool whose hover display depends on its own state**, which
        `cursor_at` and `footprint` cannot carry because they are queries the
        canvas answers from: the Clone Stamp's source marker sits at the
        pointer minus an offset only the tool knows. Such a tool raises what it
        shows through a `ToolContext` callback, as it would mid-stroke. Never
        called during a stroke, which `on_move` already covers, and not called
        when the pointer leaves, so whatever was raised stays where it was.
        """

    def on_release(self, ctx: ToolContext, x: int, y: int, modifiers=0) -> None:
        """Pointer up. A tool that records history does it here."""

    def on_text_edit(self, ctx: ToolContext, edit) -> bool:
        """One typed key, as a `tools.text_edit.TextEdit`, while
        `wants_text_input` holds. Returns whether the tool took it.

        The canvas translates keys and the tool decides what an edit means,
        the same split as `nudge`: `tools/` is Qt-free, so it never sees a
        key event. A tool that never types leaves this alone.
        """
        return False

    def stop_typing(self, ctx: ToolContext) -> bool:
        """Escape while typing: stop taking keys and keep what was typed,
        still live. Returns whether it did; False tells the canvas there is
        nothing worth keeping, so the same Escape cancels outright.
        """
        return False

    def on_double_click(self, ctx: ToolContext, x: int, y: int, modifiers=0) -> bool:
        """The primary button double-clicked at image coordinates (x, y).

        Returns whether the tool took it. Arrives after the first click's
        press and release have already run, so a tool that ignores it sees
        exactly one click; one that answers must not treat it as a press.
        """
        return False

    def nudge(self, ctx: ToolContext, dx: int, dy: int) -> bool:
        """Shift whatever this tool is holding by whole pixels.

        Returns whether anything moved, which is how the canvas decides
        whether to swallow an arrow key or pass it on to scrolling. A tool
        holding nothing says no, which is every tool that is never live.

        Here rather than in the canvas because `tools/` is Qt-free: the canvas
        turns a key into a direction and the tool decides what a direction
        means.
        """
        return False

    def cursor_at(self, ctx: ToolContext, x: int, y: int) -> str | None:
        """What the pointer should look like over image coordinates (x, y).

        Returns a **semantic name**, never a Qt cursor type: `tools/` is
        Qt-free and a test enforces it, so the tool says what the pointer means
        and the canvas owns the translation. The vocabulary is `"move"`,
        `"resize-ns"`, `"resize-ew"`, `"resize-nwse"`, `"resize-nesw"`,
        `"rotate"`, `"no-source"` and `"grab"` (the Pan tool's open hand);
        `None` means "nothing to say", which
        leaves whatever the view was already showing and is every tool that
        has no handles.

        Here rather than as canvas logic for the same reason `nudge` is: the
        canvas turns an event into coordinates, and the tool decides what those
        coordinates mean to it.
        """
        return None

    def footprint(self, ctx: ToolContext) -> np.ndarray | None:
        """The pixels one dab would cover, placed on the hovered pixel.

        A square boolean mask of any side, True where a press here would
        act, placed with its top-left at `(x - w // 2, y - h // 2)`, so an
        odd one is centred on the pointer and an even one puts the pointer on
        the lower-right of its four middle pixels. Or `None` for a tool with
        no footprint to preview, which is
        every tool without a size except the Picker, whose footprint is the
        one pixel it samples. The canvas draws its outline at the
        pointer and decides how it looks, the same split as `cursor_at`.

        **A query rather than a `ToolContext` callback, deliberately.** The
        size is option state, not in-progress state, and the hover position
        belongs to the view, so there is nothing for a tool to raise or
        clear; a callback would make every tool manage hover, tool switch and
        leave for no gain.
        """
        return None

    #: Whether the footprint outline repeats at every Mirror and Tile copy, as
    #: a press would paint there too. True for the stroke tools, which honour
    #: symmetry; a tool acting on the one pixel under the pointer says False,
    #: so no outline promises a copy the press never makes.
    #:
    #: **A capability, fixed for the class**, like `wants_secondary_drag`: the
    #: canvas asks it before placing the copy outlines, which reads no
    #: in-progress state.
    footprint_follows_symmetry = True

    #: Whether those copy outlines include the Tile copies. False for a tool
    #: that mirrors its press and does not tile it (Liquify), so the outline
    #: shows at each mirror image only. Read only where the one above is True.
    footprint_follows_tiling = True

    def adopt_selection(self, ctx: ToolContext) -> None:
        """Take the document's selection as this tool's, because this tool has
        just become active or the selection changed underneath it.

        For a tool that raises chrome over the selection rather than only over
        its own stroke, the two that show a handle frame. **The point is that
        such chrome must be up before the first press**, not raised by it: a
        frame that only appears once you have already grabbed something cannot
        tell you what there was to grab.

        Paired with `stand_down`, and the window calls one or the other on
        every tool in existence at each selection change, so both must be
        cheap and both must be safe to call repeatedly. A tool with no such
        chrome leaves both alone.
        """

    def stand_down(self, ctx: ToolContext) -> None:
        """Put away whatever `adopt_selection` raised, because another tool is
        taking over.

        **Must decline when this tool is holding nothing**, because it is
        called on every *inactive* tool at every selection change: a tool that
        cleared the shared previews unconditionally would wipe whatever the
        active tool had just put there, and the symptom is another tool's
        display vanishing on a Select All.

        Nothing to restore and nothing to record: this is chrome, not an edit.
        Anything outstanding has already been committed by the time this runs,
        the canvas committing an outgoing tool before it installs the incoming
        one.
        """

    def on_cancel(self, ctx: ToolContext) -> None:
        """The stroke was interrupted: focus lost, Escape, a document swap.

        Must leave the document as if the stroke never happened. A tool that
        merely stopped listening would leave pixels behind with no history item
        to reverse them, which is the one edit in the program that cannot be
        undone.
        """

    def undo_step(self, ctx: ToolContext) -> bool:
        """The smaller question a Ctrl+Z asks before `on_cancel`'s outright
        discard: is there an in-flight step to reverse first, while staying
        live? Returns whether it did anything.

        Reached only from Undo. **Deliberately not folded into `on_cancel`,
        which Escape and a tool switch's mid-flight interruption also reach**:
        those mean "get rid of this outright" in one press, the user's
        explicit "throw it away", and must not gain a second, gentler press
        by sharing this method's logic. A tool that is never live leaves this
        alone; one whose live content can itself be stepped back through
        (Move, which can be dragged after landing) overrides it.
        """
        return False

    def redo_step(self, ctx: ToolContext) -> bool:
        """`undo_step`'s mirror: put back the step a Ctrl+Z took away, and
        return whether it did anything. Reached only from Redo.

        **Outside `document.history` because there is nothing for the stack to
        hold.** A tool's in-flight content was never committed, so no
        `HistoryItem` describes it and none can replay it, which is exactly
        why the two Ctrl+Z presses a floating piece answers were unredoable
        until this existed. A tool that overrides `undo_step` and leaves this
        alone has a press the user cannot take back.
        """
        return False

    def can_undo_step(self, ctx: ToolContext) -> bool:
        """Whether `undo_step` would do anything, for the menu to light on.

        Needed only by a tool that can hold steps while not live: typed text
        deleted back to nothing is not live, yet Ctrl+Z still has typing to
        put back, and an Undo item enabled only off `is_live` and the stack
        would grey over it. False here, so every other tool is unchanged.
        """
        return False

    def can_redo_step(self, ctx: ToolContext) -> bool:
        """Whether `redo_step` would do anything, for the menu to grey on.

        **A method taking a context, not a property**, unlike `is_live`: a tool
        can go quiet holding a step and *then* have the ground move under it
        (a layer deleted, a real undo), so whether the step is still
        restorable is a question about the document, which a no-arg property
        cannot see. An action enabled off a record the press itself then
        declines is a menu item that does nothing when clicked.
        """
        return False

    def discard_for_step_back(self, ctx: ToolContext) -> None:
        """Throw this tool's content away because a *second* Ctrl+Z asked,
        recording whatever a Redo would need to put it back.

        **Escape and a tool switch reach `on_cancel` directly and must never
        come through here.** Those mean "get rid of this outright" in one
        press, and making them redoable is the exact change `undo_step`'s
        split from `on_cancel` exists to prevent. The default is `on_cancel`
        unchanged, so a tool that records nothing behaves as it always did.
        """
        self.on_cancel(ctx)

    def forget_step_history(self) -> None:
        """Drop any step this tool is holding for a Redo.

        Called when the document is swapped and when a History-panel jump
        discards outright, not on a tool switch. Correctness does not rest on
        it (a tool holding a record has to refuse one that no longer fits the
        document regardless), which is what lets a switched-away tool keep its
        record and offer it again on return.
        """

    def commit(self, ctx: ToolContext) -> None:
        """Land whatever this tool is holding, and record it.

        Reached from a tool switch, `Enter`, a Deselect, a click outside the
        floating content, and a focus loss. **Must be safe to call with
        nothing outstanding**: several of those fire regardless of what the
        tool is doing, and a commit path that had to be guarded at each call
        site would be guarded wrongly at one of them.
        """

    def options_changed(self, ctx: ToolContext) -> None:
        """An option-strip edit or a colour change, while this tool may or
        may not be live.

        **Must be safe to call with nothing live**, exactly like `commit`:
        every caller reaches this without knowing whether the tool is
        holding content, so the guard belongs here rather than at each call
        site. A tool that can go live overrides it to recompute its preview
        from `ctx`'s current values; one that never does leaves this no-op
        alone.
        """

    #: Wall time in milliseconds of this tool's last region compute, which
    #: the window paces `rerun_last` on: a re-run expected to cost more than a
    #: stroke step waits for the strip value to settle. A re-running tool
    #: updates it on its instance; 0 is every tool that never re-runs.
    rerun_cost_ms: float = 0.0

    def rerun_last(self, ctx: ToolContext) -> bool:
        """Re-apply the last finished gesture with the current options,
        replacing its history item, and return whether the document changed.

        Reached only from an options-strip edit or a drawing-colour change,
        while this tool is the active one and not live. A tool whose gesture
        does not depend on the colour finds its inputs unchanged and declines.
        **Must be safe to call with nothing to re-run**, as `commit` is: the
        window calls it on every such edit without knowing whether a gesture
        is still re-runnable. **Not `options_changed`**, which serves a live
        tool's preview and returns nothing.
        """
        return False

    @property
    def has_rerun(self) -> bool:
        """Whether `rerun_last` holds a gesture it could still rewrite.

        Enter's enabled state reads it: Enter ends the re-tune window, so it
        has a job while one is open even with nothing live and nothing
        selected. A property, as `is_live` is, because any recorded edit can
        close the window.
        """
        return False

    def forget_rerun(self) -> None:
        """Drop the last gesture, so no later strip edit re-runs it.

        The window calls it where this tool's options change outside the
        strip (a Settings default, Reset All): a re-run is the strip's answer
        to the strip, and the next strip edit of any kind would otherwise
        re-run the old gesture at the Settings value. **Not
        `forget_step_history`**, which also drops Move's held Redo step and
        must not fire on a Settings edit.
        """

    def symmetry_changed(self, ctx: ToolContext) -> None:
        """A mirror toggle, the tiling mode, a mirror line or the tiling settings
        changed while this tool may be live; `ctx` carries the new setting.
        Safe with nothing live, as `options_changed` is.

        A tool that writes nothing before its commit and reads `ctx.symmetry`
        per event overrides it to re-preview, so held content gains or loses
        its copies at once. Separate from `options_changed` because that one
        also speaks for option edits: a tool that announces something there
        (Move's resampling fallback) must not repeat it on a toggle. A stroke
        tool latches the setting at its press and leaves this alone.
        """


#: Named so the re-exports above are declared exports rather than leftovers a
#: tidy-up would delete: `IntOption`, `ChoiceOption` and `OptionState` are used
#: by tool modules and by the options strip through this module's name, not
#: through this module's body.
__all__ = [
    "MOD_ALT",
    "MOD_CONSTRAIN",
    "MOD_CTRL",
    "MOD_DRAGGED",
    "MOD_SECONDARY",
    "MOD_SHIFT",
    "Availability",
    "BoolOption",
    "ChoiceOption",
    "ColourOption",
    "Handles",
    "IndexOption",
    "IntOption",
    "Option",
    "OptionHolder",
    "OptionState",
    "Tool",
    "ToolContext",
    "ToolOption",
    "layer_refusal",
]
