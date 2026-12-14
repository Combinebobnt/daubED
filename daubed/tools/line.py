"""Line/Curve tool: drag a straight line, then shape it as a path of nodes
before landing it.

**Stays live after the mouse comes up, unlike every drawing tool built
before it.** A curve's handles only make sense to move once the straight line
they started as already exists, so the gesture cannot be "press, drag,
release, done" the way a stroke is. Release gives each Bezier end its handle
at one and two thirds along the segment just drawn, so the curve starts out
exactly that straight line, and from there any node or handle can be
dragged, and nodes inserted, appended, deleted or retyped, until Enter, the
Finish button, Escape, or a tool switch ends the curve.

**The curve is a `core.path` path: two or more nodes joined by cubic
segments**, each node Straight (a corner, its handles retracted onto it),
Bezier (handles stored on it and dragged by the user, one on an end node and
two on an interior one) or Spline (handles computed from its neighbours,
centripetal Catmull-Rom, never stored). The Nodes option is the type every
new node gets; changed while a path is live it retypes every node as one
Ctrl+Z step. The value is latched when a path starts and compared on each
`options_changed`, since every option and colour change arrives there, so an
unrelated change retypes nothing, and a change mid-drag is only latched.
Double-clicking a node cycles that one alone, Straight, Bezier, Spline,
Straight. A node retyped away from Bezier keeps its stored handles, unused,
so cycling back restores them.

**Gestures on a live path**, primary button, reaches screen-sized as
`_handle_at` describes, hit order walking the path from node 0 (node, out
handle, the next node's in handle, the next node), first within reach wins:

- **A node**: drag it, carrying its handles on an interior node (an end node
  leaves its one handle where it was); the Constrain key (Shift by default),
  held at any point of the drag, snaps it to 15-degree steps from its
  previous neighbour, the next one for node 0. With Ctrl, delete it, down to
  two nodes. The first drag that draws the line snaps its end the same way.
- **A Bezier handle**: drag it. On an interior node the opposite handle
  swings to stay collinear through the node, keeping its own length; Alt
  moves the one handle alone, and the next plain drag re-smooths it.
- **The line body**: insert a node of the Nodes type there and drag it. A
  Bezier node splits a curved segment by de Casteljau, rescaling its Bezier
  neighbours' handles, so the shape stays to rounding, and takes rounded
  thirds on a straight one, so it stays straight. A Straight node inserted
  makes a corner there, and a Spline neighbour recomputes from the new node,
  so either can change the shape. With Ctrl, append as below.
- **Anywhere else**: commit and start a new line. With Ctrl, append a node
  after the nearer end node and drag it.

A secondary press never inserts or appends: it drags a node or handle, and
otherwise starts a secondary-colour line. A Ctrl double-click is taken and
does nothing, so it deletes once, with its first press.

**Straightness is decided per segment from integer inputs**, since spline
handles are floats and an exact collinearity test does not survive them.
`flat_straight` sends a segment's Bresenham points through `line_points`;
`walk_straight` (a superset) lets the anti-aliased walk follow the exact
segment. Two Bezier nodes still draw exactly the single cubic a released
line always has. `core.path` has the clauses.

**Nothing touches the document until the final commit.** Every intermediate
state, the initial drag and every later handle move alike, reaches the
display only as a floating preview block and a set of handles; a Ctrl+Z that
landed mid-drag has nothing to restore because nothing was ever written. Only
`commit` writes pixels, once, following the same rect-local pattern the Fill
tool uses: resolve the value, clip to the selection, snapshot the original
pixels, write, touch the layer, then invalidate it.

**A feathered selection blends the line through its coverage** on
truecolour with Edge Smooth, out to the faintest tail rather than only inside
the 50% edge the ants trace. The preview shows it as the colour at the
coverage's fraction of its alpha, which is what lands for an opaque colour,
and the undo record holds every pixel the blend moved, so a Ctrl+Z takes back
the tail too. With Edge Stipple, which an indexed image always uses, the
feather is dithered instead. A hard selection keeps the boolean write
untouched, byte for byte.

**Width, Tip, Hardness, Anti-alias, Edge and Blend are the Brush's own**,
derived as the Brush derives them, and the line is rasterised from the
Brush's dab kernels rather than stroked through `StrokeTool`, which writes
per segment and so cannot stay live. The kernels are folded by maximum along
the path into one coverage footprint, composited once at commit.

- **The hard path** is the boolean footprint and the write above, unchanged:
  derived hardness 100, no derived anti-alias, and an indexed layer,
  Overwrite or an opaque Normal colour, except under a feathered selection
  with Edge Stipple. Everything else takes the coverage path.
- **Anti-aliased, the dabs sit between pixels at every zoom**, since a line
  knows its exact geometry. They walk each segment exactly while it is
  `walk_straight` (no controls yet, collinear ones, or the rounded defaults a
  release places, about which a float Bezier would wobble), else the float
  Bezier. Dashes there measure Chebyshev arc length, the step count a hard
  dash counts, so toggling Anti-alias keeps a diagonal dash's length.
- **A colour of alpha 0 lands nothing outside Overwrite**, returning before
  the composite: every layer mode source-overs, which zeroes an alpha-0
  result's RGB, so a write would record an undo item that visibly does
  nothing.

**End caps** (Start cap, End cap, each None, Round, Dot or Arrow, and Cap
size, one strip group) sit on the first and last node, so a delete or append
moves them with the end. Dot and Arrow are `S = cap_size * width + 2` pixels,
at most `MAX_CAP_PX`. The order is `core.pen.line_footprint`'s: trim the body
by each cap's length, dash the trimmed body, stamp it, then fold the caps in
by maximum. So caps are never dashed, a start cap shifts the dash phase by its
trim, and all of it happens before `symmetry_union`, so every mirror and tile
copy carries its caps. An arrow points along the chord from `S` back along the
untrimmed path to its end, taken from the fine path in every mode, so ticking
Anti-alias never turns the head; a path with no length has no direction and
draws its arrow as None. Caps take whichever pen path the line's own settings
pick. `core.pen` has the shapes.

**The preview is read against the latched layer**, as the commit is, and is
a floating block drawn source-over above the whole composite, so it is
literally what lands only where that layer is at full opacity in Normal
mode, its pixel is opaque and nothing above covers the line. Not literally
what lands: an Overwrite with a clear or translucent colour cannot preview
its hole, an indexed transparent index previews as nothing but commits a
hole, and a layer below or above shows through or over the block.

**A plain press away from every node, handle and the line itself commits the
curve in hand and starts a new one from that press.** This is a deliberate
departure from this program's usual rule that nothing lands except on an
explicit commit: a drawing tool used repeatedly should not need a keyboard
trip between every two strokes.

**Ctrl+Z on a live curve steps back through completed edits one at a time**
(a drag that moved something, an insert or append with its drag, a delete,
a double-click retype, a Nodes retype of every node), each one recorded as a
snapshot of the whole path before it, which is only a tuple of frozen nodes,
so a path needs no limit on its number of nodes. The Nodes option itself is not put
back, as no option is on any live tool; the geometry is. A further press
with nothing smaller left to revert discards the whole curve outright
(handled by the tool base's own `discard_for_step_back` fallback). Redo
mirrors it in reverse, chained through a single slot the way `MoveBoundsTool`
threads its own two undo records, generalised here to a genuine multi-entry
stack since a curve can be dragged an arbitrary number of times before being
landed, where a resize or move frame only ever carries one outstanding delta.

**The layer and the colour role are each latched once, at the press that
starts the curve, and resolved again only at commit.** Latching the *role*
(which button drew this) rather than the *value* is what lets a colour
changed while the curve is still live reach the eventual commit through
`options_changed`.

**Mirror painting lands the curve's mirror images too, in the same one
write.** The primary's footprint is built once and flipped into place at each
mirror image (`core.geometry.symmetry_union`), combined by maximum, then
narrowed by the selection (which is not mirrored) and written as one history
item. The handles stay the primary's: a copy is preview, not something to
grab. The toggles are read from each event's context rather than latched
at press, since nothing is written before the commit, so a live curve gains
or loses its copies the moment one changes.

**Tile painting repeats the curve across the lattice the same way**: the
footprint is kept whole on a tiled axis, so a curve run off one edge comes
back in at the other, and `symmetry_union` lands every translate, with no
copy limit. With Copies across or down set, each mirror image repeats only
along its own run, the mirrored way on a flipped axis, as a dab's copies do.
The dashes are the primary's, so every copy carries them. On a
large image a live curve previews as with tiling off (`preview_symmetry`),
and every copy lands at the commit.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import NamedTuple

import numpy as np

from daubed.core.clipboard import PixelBlock
from daubed.core.geometry import (
    Rect,
    preview_symmetry,
    snap_angle,
    symmetry_pattern,
    symmetry_source,
    symmetry_union,
)
from daubed.core.history import commands
from daubed.core.layer import BlendMode, PixelKind
from daubed.core.path import (
    Node,
    append,
    delete,
    drag_handle,
    hit,
    insert,
    move_node,
    retype,
    retype_all,
    used_handles,
)
from daubed.core.path import default_controls as _default_controls
from daubed.core.pen import MAX_CAP_PX, line_footprint
from daubed.core.selection import clip_coverage, clip_window, pack_mask
from daubed.core.stamp import TIP_ROUND, blend_in_place, stipple_mask
from daubed.tools.base import (
    MOD_ALT,
    MOD_CONSTRAIN,
    MOD_CTRL,
    MOD_SECONDARY,
    ChoiceOption,
    Handles,
    IntOption,
    OptionState,
    Tool,
    ToolContext,
)
from daubed.tools.frame import HANDLE_RADIUS_PX
from daubed.tools.paint_blend import (
    OVERWRITE,
    PaintMode,
    blend_for_layer,
    blend_option_state,
    paint_composite,
)
from daubed.tools.paint_options import (
    antialias_option,
    blend_option,
    derived_antialias,
    derived_hardness,
    edge_option,
    edge_option_state,
    hardness_option,
)
from daubed.tools.stroke import MAX_SIZE, tip_option

STYLE_CHOICES = (
    ("solid", "Solid"),
    ("dash", "Dash"),
    ("dot", "Dot"),
)

NODE_CHOICES = (
    ("straight", "Straight"),
    ("bezier", "Bezier"),
    ("spline", "Spline"),
)

CAP_CHOICES = (
    ("none", "None"),
    ("round", "Round"),
    ("dot", "Dot"),
    ("arrow", "Arrow"),
)

#: The end caps' strip group: Start cap in the strip, the rest in its popup.
CAP_GROUP = "caps"

#: Every Cap size step is visible at width 1, where a cap is 4 to 10 px.
CAP_SIZE_MIN, CAP_SIZE_MAX, CAP_SIZE_DEFAULT = 2, 8, 3

#: The angle step the Constrain key snaps a line end to, rotation's own step.
LINE_SNAP_DEGREES = 15

#: What a double-click on a node turns it into.
_NEXT_KIND = {"straight": "bezier", "bezier": "spline", "spline": "straight"}

WIDTH_TIP = "Line thickness, in pixels, odd or even, the Brush's Size for a line."

STYLE_TIP = "Solid, or a dashed or dotted run stepped along the line."

NODES_TIP = (
    "The type every new node gets, and changed while a line is live, every node"
    " of it: Straight makes corners, Bezier has handles to drag, Spline bends"
    " smoothly through its nodes. Double-click a node to change that one alone."
)


def cap_tip(which: str) -> str:
    """The tooltip of the cap at the line's `which` ("first", "last") node."""
    return (
        f"How the line ends at its {which} node: None as the Tip draws it; Round as"
        " a Round tip does, so a solid line with the Round tip or Anti-alias looks"
        " the same as with None; Dot one dab and Arrow a head pointing out of the"
        " line, both as big as Cap size makes them."
    )


CAP_SIZE_TIP = (
    "How big a Dot or Arrow cap is: this many line widths plus two pixels across,"
    f" at most {MAX_CAP_PX}."
)


Path = tuple[Node, ...]


def _straight(p0: tuple[int, int], p3: tuple[int, int], kind: str) -> Path:
    """The path of an initial drag: two nodes with no handles yet, which
    reads as the straight line between them."""
    return (Node(p0, kind), Node(p3, kind))


def _released(nodes: Path) -> Path:
    """`nodes` with the handles a release places on a bezier node, at one
    and two thirds. Another kind gets none, so a later retype to bezier
    derives them from the path as it then stands."""
    first, last = nodes
    c1, c2 = _default_controls(first.point, last.point)
    if first.kind == "bezier":
        first = replace(first, h_out=c1)
    if last.kind == "bezier":
        last = replace(last, h_in=c2)
    return (first, last)


def _handles_for(nodes: Path) -> Handles:
    """The chrome for `nodes`: every node a point, a straight one a corner
    too, and each bezier node's handles a control leashed to its node."""
    controls, leashes = [], []
    for i, node in enumerate(nodes):
        for _part, handle in used_handles(nodes, i):
            controls.append(handle)
            leashes.append((node.point, handle))
    return Handles(
        points=tuple(node.point for node in nodes),
        leashes=tuple(leashes),
        controls=tuple(controls),
        corners=tuple(node.point for node in nodes if node.kind == "straight"),
    )


@dataclass(frozen=True)
class _RevertedPath:
    """What one Ctrl+Z on the live curve reverted: the whole path as it stood
    before the revert, kept so a Redo can put it back. Chained through
    `earlier` the way `MoveBoundsTool`'s own pair of undo records is,
    generalised to as many entries as there have been drags."""

    after: Path
    earlier: object = None


@dataclass(frozen=True)
class _DiscardedCurve:
    """What a Ctrl+Z with no smaller drag left to revert throws away: the
    whole curve, kept so a Redo can bring it back exactly as it stood,
    including whatever drag history was still available to revert further.

    `document` and `undo_items` are what the restore is checked against, the
    same test `MoveTool` applies to its discarded piece: an edit made or
    undone since the discard means the Redo belongs to the document first."""

    nodes: Path
    layer_uid: int
    secondary: bool
    drag_log: tuple[Path, ...]
    document: object
    undo_items: tuple
    earlier: object = None


@dataclass(frozen=True)
class _Pen:
    """What a line paints with, derived from the options and the latched
    layer as the Brush derives a dab's: see the module docstring."""

    side: int
    #: The tip the kernel is built from: Round wherever the rim is anti-aliased.
    tip: str
    hardness: int
    antialias: bool
    mode: PaintMode
    indexed: bool
    #: Whether a partly covered pixel is stippled: indexed, or Edge Stipple.
    stipple: bool
    #: Whether nothing lands at all: a clear colour outside Overwrite.
    empty: bool
    #: Whether the boolean write is exact: see `LineTool._pen`.
    hard: bool


class _Shape(NamedTuple):
    """Where a line lands: `mask` over `window`, the fraction that lands
    there as uint8 (None where it lands whole), and each copy's rect."""

    window: Rect
    mask: np.ndarray
    coverage: np.ndarray | None
    copies: tuple[Rect, ...]


def _paints_something(region: np.ndarray, kind, mask: np.ndarray, value) -> bool:
    """Whether writing `value` through `mask` would change any pixel of the
    already window-local `region`.

    A window-local cousin of `fill.writes_anything`: this mask is already
    cropped to the line's own bounding box, so widening it back out to the
    whole layer just to reuse that check would allocate a document-sized
    boolean for every commit.
    """
    if not mask.any():
        return False
    existing = region[mask]
    if kind is PixelKind.INDEX8:
        return bool((existing != value).any())
    return bool((existing != np.asarray(value, dtype=np.uint8)).any())


def _scaled_alpha(alpha: np.ndarray, coverage: np.ndarray) -> np.ndarray:
    """`alpha` at `coverage / 255` of itself: a colour previewed through a
    feather, which source-over draws as the blend lands for an opaque one."""
    scaled = alpha.astype(np.float32) * coverage.astype(np.float32) / np.float32(255.0)
    return np.rint(scaled).astype(np.uint8)


class LineTool(Tool):
    """Drag a straight line, then bend it into a curve before landing it."""

    name = "line"
    title = "Line/Curve"

    #: A right-drag draws with the secondary colour, as every other drawing
    #: tool here does.
    wants_secondary_drag = True

    #: Drawing inside a selection is not a statement about being finished
    #: with the region: landing a curve should not also cost a second Ctrl+Z
    #: clearing a selection the gesture never touched.
    deselects_on_commit = False

    def __init__(self) -> None:
        super().__init__()
        #: The curve in hand, None when nothing is live.
        self._nodes: Path | None = None
        #: True from the first press of a curve until its first release: the
        #: straight-line drag that has not yet earned interior handles.
        self._initial = False
        #: Which node or handle a drag in the *editing* phase is moving,
        #: as `(part, index)` from `core.path.hit`.
        self._dragging: tuple[str, int] | None = None
        #: The whole path at the press that started that drag.
        self._drag_before: Path | None = None
        #: Alt latched at the start of a handle drag: move that handle alone.
        self._drag_alt = False
        #: `(at_end, kind)` while the dragged node is one this drag appended.
        self._appending: tuple[bool, str] | None = None
        #: The Nodes value when this path started, or as last seen while it
        #: was live: a strip retype happens only when the value differs, so a
        #: colour change or an unrelated Settings edit retypes nothing.
        self._kind_latch: str | None = None
        self._layer_uid: int | None = None
        #: Which button started this curve, not which colour it resolved to
        #: at press time: see the module docstring for why the role is what
        #: is latched.
        self._secondary = False
        #: The whole path before each completed edit that changed it (a drag
        #: that moved something, an insert or append with its drag, a
        #: delete, a retype), oldest first: what `undo_step` pops from and
        #: `redo_step` pushes back onto.
        self._drag_log: list[Path] = []
        self._undone: _RevertedPath | _DiscardedCurve | None = None

    def options_schema(self) -> tuple:
        return (
            IntOption(
                name="width",
                label="Width",
                minimum=1,
                maximum=MAX_SIZE,
                default=1,
                suffix=" px",
                tip=WIDTH_TIP,
            ),
            tip_option(),
            hardness_option(100),
            antialias_option(),
            edge_option(),
            blend_option(),
            ChoiceOption(
                name="style",
                label="Style",
                choices=STYLE_CHOICES,
                default="solid",
                tip=STYLE_TIP,
            ),
            ChoiceOption(
                name="nodes",
                label="Nodes",
                choices=NODE_CHOICES,
                default="bezier",
                tip=NODES_TIP,
            ),
            ChoiceOption(
                name="start_cap",
                label="Start cap",
                choices=CAP_CHOICES,
                default="none",
                tip=cap_tip("first"),
                group=CAP_GROUP,
            ),
            ChoiceOption(
                name="end_cap",
                label="End cap",
                choices=CAP_CHOICES,
                default="none",
                tip=cap_tip("last"),
                group=CAP_GROUP,
            ),
            IntOption(
                name="cap_size",
                label="Cap size",
                minimum=CAP_SIZE_MIN,
                maximum=CAP_SIZE_MAX,
                default=CAP_SIZE_DEFAULT,
                tip=CAP_SIZE_TIP,
                group=CAP_GROUP,
            ),
        )

    def option_state(self, name: str, document=None) -> OptionState:
        """Blend and Edge grey on an indexed document, as the Brush's do."""
        if name == "blend":
            return blend_option_state(self, document)
        if name == "edge":
            return edge_option_state(self, document)
        return super().option_state(name, document)

    @property
    def is_live(self) -> bool:
        return self._nodes is not None

    @property
    def nodes(self) -> Path | None:
        """The curve in hand as a `core.path` path, or None."""
        return self._nodes

    # ------------------------------------------------------------------
    # Pointer handling
    # ------------------------------------------------------------------

    def on_press(self, ctx: ToolContext, x: int, y: int, modifiers=0) -> None:
        if self._nodes is not None:
            if self._initial:
                # The initial drag is still running (the button is already
                # held); a second press mid-drag is not a gesture this tool
                # defines.
                return
            if self._edit_press(ctx, x, y, modifiers):
                return
            # Off every handle and the body: land the curve in hand and start
            # a new one from this press. See the module docstring for why this
            # is the one deliberate exception to "nothing lands except on an
            # explicit commit".
            self.commit(ctx)

        if not ctx.check_paint():
            return
        self._kind_latch = self.option("nodes")
        self._nodes = _straight((x, y), (x, y), self._kind_latch)
        self._initial = True
        self._dragging = None
        self._drag_before = None
        self._drag_alt = False
        self._appending = None
        # The layer is remembered rather than re-read, the same reason a
        # stroke remembers it: an active-layer change mid-curve must not
        # land the drawing somewhere else.
        self._layer_uid = ctx.layer.uid
        self._secondary = bool(modifiers & MOD_SECONDARY)
        self._drag_log = []
        self._undone = None
        self._preview(ctx)

    def _edit_press(self, ctx: ToolContext, x: int, y: int, modifiers) -> bool:
        """A press on the live path after its first release; False when it
        lands off the path and the caller commits and starts a new one.

        A primary press on a node drags it, or with Ctrl deletes it (down to
        two nodes); on a handle drags it, Ctrl or not; on the body inserts a
        node there and drags it, or drags the segment's end node the insert
        would land on; anywhere else, with Ctrl, appends a node after the
        nearer end and drags it, as a Ctrl press on the body does.
        A secondary press never inserts or appends: it drags a node or handle
        and is otherwise a new secondary line.
        """
        nodes = self._nodes
        target = self._handle_at(ctx, x, y)
        primary = not modifiers & MOD_SECONDARY
        ctrl = primary and bool(modifiers & MOD_CTRL)
        if target is not None and target.part == "body" and not primary:
            target = None
        if target is None and not ctrl:
            return False
        if target is not None and target.part == "node" and ctrl:
            if len(nodes) > 2:
                self._drag_log.append(nodes)
                self._nodes = delete(nodes, target.index)
                self._undone = None
                self._preview(ctx)
            return True
        before = nodes
        self._appending = None
        if target is None or (target.part == "body" and ctrl):
            (fx, fy), (lx, ly) = nodes[0].point, nodes[-1].point
            # A tie goes to the end, the side a path grows from as it is drawn.
            at_end = math.hypot(x - lx, y - ly) <= math.hypot(x - fx, y - fy)
            kind = self.option("nodes")
            self._appending = (at_end, kind)
            nodes = append(nodes, (x, y), kind, at_end=at_end)
            part, index = "node", len(nodes) - 1 if at_end else 0
        elif target.part == "body":
            inserted = insert(nodes, target.index, target.t, self.option("nodes"))
            ends = (nodes[target.index].point, nodes[target.index + 1].point)
            if inserted[target.index + 1].point in ends:
                # It would stack on a node, as beside a click's dot: grab that node.
                part, index = "node", target.index + ends.index(inserted[target.index + 1].point)
            else:
                nodes = inserted
                part, index = "node", target.index + 1
        else:
            part, index = target.part, target.index
        self._nodes = nodes
        self._dragging = (part, index)
        self._drag_before = before
        self._drag_alt = part != "node" and bool(modifiers & MOD_ALT)
        # A fresh drag beats whatever a Ctrl+Z could still ask back, the same
        # rule `MoveBoundsTool.on_press` follows once a grip is actually taken.
        self._undone = None
        if nodes is not before:
            self._preview(ctx)
        return True

    def on_double_click(self, ctx: ToolContext, x: int, y: int, modifiers=0) -> bool:
        """A double-click on a node retypes it, Straight, Bezier, Spline,
        Straight, leaving the strip alone. Its first press already began a
        drag that moved nothing. With Ctrl held it is taken and does nothing,
        so a Ctrl double-click deletes once, with its first press, and never
        retypes whatever node slid under the second click."""
        if self._nodes is None or self._initial:
            return False
        if modifiers & MOD_CTRL:
            return True
        target = self._handle_at(ctx, x, y)
        if target is None or target.part != "node":
            return False
        nodes = self._nodes
        self._drag_log.append(nodes)
        self._nodes = retype(nodes, target.index, _NEXT_KIND[nodes[target.index].kind])
        self._undone = None
        self._preview(ctx)
        return True

    def on_move(self, ctx: ToolContext, x: int, y: int, modifiers=0) -> None:
        nodes = self._nodes
        if nodes is None:
            return
        if self._initial:
            self._nodes = move_node(nodes, 1, self._initial_end(x, y, modifiers))
            self._preview(ctx)
            return
        if self._dragging is None:
            return
        part, index = self._dragging
        point = (x, y)
        if part == "node":
            if modifiers & MOD_CONSTRAIN:
                # From the previous neighbour, or the next one for node 0.
                anchor = nodes[index - 1 if index else 1].point
                point = snap_angle(anchor, x, y, LINE_SNAP_DEGREES)
            if self._appending is not None:
                # Redone from the path before the append, so both new handles
                # sit a third of the segment as it now is, not as pressed.
                at_end, kind = self._appending
                self._nodes = append(self._drag_before, point, kind, at_end=at_end)
            else:
                self._nodes = move_node(nodes, index, point)
        else:
            self._nodes = drag_handle(nodes, index, part, point, smooth=not self._drag_alt)
        self._preview(ctx)

    def on_modifiers_changed(self, ctx: ToolContext, x: int, y: int, modifiers=0) -> None:
        self.on_move(ctx, x, y, modifiers)

    def _initial_end(self, x: int, y: int, modifiers) -> tuple[int, int]:
        """Where the first drag puts the line's end: the pointer, or with the
        Constrain key held, snapped from the start node."""
        if modifiers & MOD_CONSTRAIN:
            return snap_angle(self._nodes[0].point, x, y, LINE_SNAP_DEGREES)
        return (x, y)

    def on_release(self, ctx: ToolContext, x: int, y: int, modifiers=0) -> None:
        if self._nodes is None:
            return
        if self._initial:
            end = self._initial_end(x, y, modifiers)
            self._nodes = _released(move_node(self._nodes, 1, end))
            self._initial = False
            self._preview(ctx)
            return
        if self._dragging is not None:
            before = self._drag_before
            self._end_drag()
            if self._nodes != before:
                self._drag_log.append(before)
            self._preview(ctx)

    def _end_drag(self) -> None:
        self._dragging = None
        self._drag_before = None
        self._drag_alt = False
        self._appending = None

    def cursor_at(self, ctx: ToolContext, x: int, y: int) -> str | None:
        """`"move"` over a node or handle; the body, where a press inserts,
        has no cursor name of its own and keeps the tool's default."""
        target = self._handle_at(ctx, x, y)
        return "move" if target is not None and target.part != "body" else None

    def _handle_at(self, ctx: ToolContext, x: int, y: int):
        """The node, handle or body `(x, y)` is close enough to grab, as a
        `core.path.Hit`, or None.

        Screen-sized, following `FrameGesture.grip_at`'s own trick: a fixed
        reach in image pixels would be unreachable at deep zoom and
        unmissable zoomed out, so the reach is a screen size divided by the
        current scale. The body also reaches half the width and a pixel from
        its centre line, so a wide line is grabbable wherever it is drawn.
        Nothing is grabbable before the first release.
        """
        if self._nodes is None or self._initial:
            return None
        reach = HANDLE_RADIUS_PX / max(ctx.scale, 1e-6)
        body = max(reach, int(self.option("width")) / 2 + 1)
        return hit(self._nodes, x, y, reach, body)

    # ------------------------------------------------------------------
    # The live preview
    # ------------------------------------------------------------------

    def options_changed(self, ctx: ToolContext) -> None:
        """Re-render, and when Nodes now differs from the value latched for
        this path, retype every node to it as one Ctrl+Z step. Every option
        change and colour change arrives here, a Settings default edit too,
        so a value equal to the latch retypes nothing, and a retype that
        changes no node logs nothing. During the initial drag or a drag of a
        node or handle the new value is only latched."""
        if self._nodes is None:
            return
        kind = self.option("nodes")
        if kind != self._kind_latch:
            self._kind_latch = kind
            if not self._initial and self._dragging is None:
                retyped = retype_all(self._nodes, kind)
                if retyped != self._nodes:
                    self._drag_log.append(self._nodes)
                    self._nodes = retyped
                    self._undone = None
        self._preview(ctx)

    def symmetry_changed(self, ctx: ToolContext) -> None:
        """A live curve gains or loses its copies at once."""
        if self._nodes is not None:
            self._preview(ctx)

    def _preview(self, ctx: ToolContext) -> None:
        if self._nodes is None:
            return
        ctx.show_floating_preview(self._preview_block(ctx))
        if not self._initial:
            ctx.show_handles(_handles_for(self._nodes))

    def _preview_block(self, ctx: ToolContext) -> PixelBlock | None:
        """The floating block for the curve in hand, read against the
        latched layer as the commit will be, never `ctx.layer`."""
        document = ctx.document
        index = document.layer_index_by_uid(self._layer_uid)
        if index is None:
            return None
        layer = document.layers[index]
        value = ctx.value_for(MOD_SECONDARY if self._secondary else 0)
        pen = self._pen(layer, value, document.selection)
        if pen.empty:
            return None
        shape = self._shape(ctx, pen, self._nodes, preview=True)
        if shape is None:
            return None
        return self._block(ctx, layer, pen, value, shape)

    def _pen(self, layer, value, selection) -> _Pen:
        """The derived settings a line on `layer` in `value` paints with.

        Anti-alias and Hardness are derived exactly as the Brush derives them.
        `hard` is the Brush's own short-circuit rule (full hardness, no
        anti-aliasing, and an indexed layer, Overwrite or an opaque Normal
        colour) plus one clause the Brush lacks: a feathered selection with
        Edge Stipple (always so on indexed), which the boolean write would
        blend rather than stipple.
        """
        side = max(1, int(self.option("width")))
        stored_tip = self.option("tip")
        antialias = derived_antialias(bool(self.option("antialias")), side, stored_tip)
        hardness = derived_hardness(self.option("hardness"), side, antialias)
        indexed = layer.kind is PixelKind.INDEX8
        mode = blend_for_layer(self, layer)
        stipple = indexed or self.option("edge") == "stipple"
        alpha = 255 if indexed else int(value[3])
        feathered = selection is not None and selection.coverage is not None
        hard = (
            hardness == 100
            and not antialias
            and (indexed or mode is OVERWRITE or (mode is BlendMode.NORMAL and alpha == 255))
            and not (feathered and stipple)
        )
        return _Pen(
            side=side,
            tip=TIP_ROUND if antialias else stored_tip,
            hardness=hardness,
            antialias=antialias,
            mode=mode,
            indexed=indexed,
            stipple=stipple,
            # Every layer mode source-overs, which zeroes an alpha-0 result's RGB.
            empty=not indexed and alpha == 0 and mode is not OVERWRITE,
            hard=hard,
        )

    def _path(self, pen: _Pen, nodes: Path) -> tuple[Rect, np.ndarray]:
        """The pen's footprint in scene space, end caps included: a boolean
        mask on the hard path, float coverage in 0..1 otherwise.

        Anti-aliased, the dabs walk `core.path.fine_path`: the exact segment
        while the curve is still straight (no controls yet, collinear ones,
        or the rounded defaults a release places, which a float Bezier would
        wobble about), else the float Bezier. Otherwise they sit on
        `core.path.flatten`'s Bresenham points. The caps sit on the first and
        last node, so a delete or append moves them with the end.
        """
        return line_footprint(
            nodes,
            pen.side,
            pen.tip,
            pen.hardness,
            antialias=pen.antialias,
            hard=pen.hard,
            style=self.option("style"),
            start_cap=self.option("start_cap"),
            end_cap=self.option("end_cap"),
            cap_size=self.option("cap_size"),
        )

    def _shape(self, ctx: ToolContext, pen: _Pen, nodes: Path, *, preview=False):
        """Where the curve lands, document- and selection-clipped, or None
        when nothing survives.

        Shared by the preview and the commit so the two cannot disagree about
        where the edge is. The copies are the primary's footprint flipped and
        moved into place, so a dashed line's copies carry its dashes rather
        than restarting the pattern from their own ends. A `preview` asks
        `preview_symmetry`, which on a large image leaves the tiled copies
        to the commit; the stipple's pattern is always the full setting's,
        so the preview dithers as the commit will.
        """
        document = ctx.document
        size, symmetry = document.size, ctx.symmetry
        rect, source = self._path(pen, nodes)
        if rect.is_empty:
            return None
        if preview:
            symmetry = preview_symmetry(rect, size, symmetry)
        # With the centre lines, `rect` clipped to the document on every axis
        # but a tiled one, where a translate can bring the rest back onto it.
        window = symmetry_source(rect, size, symmetry)
        if window.is_empty:
            return None
        local = Rect(window.x - rect.x, window.y - rect.y, window.w, window.h)
        footprint = source[local.slices()]
        copies = (window,)
        if symmetry.active:
            union = symmetry_union(window, (footprint,), size, symmetry)
            if union is None:
                return None
            window, (footprint,), copies = union
        selection = document.selection
        if pen.hard:
            if selection is not None and selection.coverage is not None:
                # The whole `> 0` tail, not `window()`'s 50% shape.
                coverage = np.where(footprint, selection.coverage_window(window), np.uint8(0))
                mask = coverage > 0
                return _Shape(window, mask, coverage, copies) if mask.any() else None
            mask = clip_window(footprint, selection, window)
            if mask is None or not mask.any():
                return None
            return _Shape(window, mask, None, copies)
        # Multiplied in after the union, since the selection is not mirrored,
        # then quantised once, as the Brush's buffer holds it.
        clipped = clip_coverage(footprint, selection, window)
        if clipped is None:
            return None
        quantised = np.rint(np.minimum(np.maximum(clipped, 0.0), 1.0) * 255.0).astype(np.uint8)
        if not pen.stipple:
            mask = quantised > 0
            return _Shape(window, mask, quantised, copies) if mask.any() else None
        pattern = symmetry_pattern(size, ctx.symmetry)
        mask = np.zeros(quantised.shape, dtype=bool)
        # Per copy, not across the window: copies at opposite corners span the image.
        for copy in copies:
            part = Rect(copy.x - window.x, copy.y - window.y, copy.w, copy.h).slices()
            mask[part] = stipple_mask(
                quantised[part].astype(np.float32) / 255.0, copy.x, copy.y, pattern=pattern
            )
        return _Shape(window, mask, None, copies) if mask.any() else None

    @staticmethod
    def _landed(before: np.ndarray, pen: _Pen, value, shape: _Shape) -> np.ndarray:
        """What lands on the masked pixels `before` (`region[shape.mask]`)
        on the coverage path, as the Brush's `_write` computes it."""
        if pen.indexed:
            return np.full(before.shape, value, dtype=np.uint8)
        if pen.stipple:
            # A stippled pixel is fully covered: the raw write is exactly that
            # for Overwrite and an opaque Normal colour.
            if pen.mode is OVERWRITE or (pen.mode is BlendMode.NORMAL and int(value[3]) == 255):
                return np.broadcast_to(np.asarray(value, dtype=np.uint8), before.shape).copy()
            fraction = np.ones(before.shape[0], dtype=np.float32)
        else:
            fraction = shape.coverage[shape.mask].astype(np.float32) / 255.0
        return paint_composite(before[None], value, fraction[None], pen.mode)[0]

    def _block(self, ctx: ToolContext, layer, pen: _Pen, value, shape: _Shape) -> PixelBlock:
        document = ctx.document
        window, mask = shape.window, shape.mask
        indexed = document.kind is PixelKind.INDEX8
        dims = (window.h, window.w) if indexed else (window.h, window.w, 4)
        # A fresh array every call: the canvas caches a shown block by identity.
        pixels = np.empty(dims, dtype=np.uint8)
        # Filled through the whole window, not the mask: the canvas draws nothing
        # outside a block's mask, and a masked write was ~90% of a 5000x5000 move.
        if indexed:
            pixels[...] = value
        else:
            pixels.view(np.uint32)[..., 0] = np.asarray(value, dtype=np.uint8).view(np.uint32)[0]
        normal = pen.mode is BlendMode.NORMAL
        if indexed or (normal and pen.stipple and int(value[3]) == 255):
            pass
        elif pen.hard or (normal and not pen.stipple):
            if shape.coverage is not None:
                pixels[..., 3] = _scaled_alpha(pixels[..., 3], shape.coverage)
        else:
            region = layer.pixels[window.slices()]
            pixels[mask] = self._landed(region[mask], pen, value, shape)
        return PixelBlock(
            pixels=pixels,
            kind=document.kind,
            origin=window.top_left,
            palette=document.palette,
            mask=mask,
        )

    # ------------------------------------------------------------------
    # Ending
    # ------------------------------------------------------------------

    def commit(self, ctx: ToolContext) -> None:
        """Land the curve in hand as one write, following `FillTool.on_press`'s
        rect-local pattern. Safe with nothing outstanding, as every commit
        path needs."""
        if self._nodes is None:
            return
        if not ctx.check_commit_to(self._layer_uid):
            # Locked or hidden since the press: nothing was written, so this is a cancel.
            self.on_cancel(ctx)
            return
        nodes = self._nodes
        if self._initial:
            # Committed (Enter, a tool switch) before the first release ever
            # happened: land what that release would have placed.
            nodes = _released(nodes)
        layer_uid, secondary = self._layer_uid, self._secondary
        self._reset(ctx)

        document = ctx.document
        index = document.layer_index_by_uid(layer_uid)
        if index is None:
            # The layer this curve started on is gone.
            return
        layer = document.layers[index]

        value = ctx.value_for(MOD_SECONDARY if secondary else 0)
        pen = self._pen(layer, value, document.selection)
        if pen.empty:
            return
        # Re-clipped here rather than reusing the preview's: the selection may
        # have changed while the curve was live.
        shape = self._shape(ctx, pen, nodes)
        if shape is None:
            return
        window, narrowed, coverage = shape.window, shape.mask, shape.coverage
        region = layer.pixels[window.slices()]
        if not pen.hard:
            before = region[narrowed]
            out = self._landed(before, pen, value, shape)
            moved = out != before
            if moved.ndim == 2:
                moved = moved.any(axis=1)
            if not moved.any():
                return
            # The history mask is what moved, faint tail included.
            changed = np.zeros(narrowed.shape, dtype=bool)
            changed[narrowed] = moved
            original = region[changed]
            region[changed] = out[moved]
            narrowed = changed
        elif coverage is not None:
            candidate = region.copy()
            candidate[narrowed] = value
            written = blend_in_place(region, candidate, coverage)
            if written is None:
                return
            narrowed, original = written
        else:
            if not _paints_something(region, layer.kind, narrowed, value):
                # Drawing the exact value already there should not cost an
                # undo press.
                return
            original = region[narrowed].copy()
            region[narrowed] = value
        layer.touch()
        # Each copy rather than the window, which spans the gap between them.
        for rect in shape.copies:
            ctx.invalidate(rect, layer)
        packed = None if narrowed.all() else pack_mask(narrowed)
        commands.record_pixel_diff(
            document, window, packed, original, index, description="Line"
        )

    def on_cancel(self, ctx: ToolContext) -> None:
        """Escape, a focus loss or a document swap. Nothing was ever written
        to the document, so the preview and handles are the only things to
        take down."""
        self._reset(ctx)

    def _reset(self, ctx: ToolContext) -> None:
        self._nodes = None
        self._initial = False
        self._dragging = None
        self._drag_before = None
        self._drag_alt = False
        self._appending = None
        self._kind_latch = None
        self._layer_uid = None
        self._secondary = False
        self._drag_log = []
        self._undone = None
        ctx.show_floating_preview(None)
        ctx.show_handles(None)

    # ------------------------------------------------------------------
    # Ctrl+Z while live
    # ------------------------------------------------------------------

    def undo_step(self, ctx: ToolContext) -> bool:
        """Reverse the last completed edit, one at a time.

        A curve with no edit logged yet declines, which is correct: there is
        nothing smaller than the whole curve to revert, so the caller's own
        fallback (`discard_for_step_back`) takes over. Mid-drag, it abandons
        that drag instead, since the drag's indices name the path it began on.
        """
        if self._dragging is not None:
            self._nodes = self._drag_before
            self._end_drag()
            self._preview(ctx)
            return True
        if not self._drag_log:
            return False
        before = self._drag_log.pop()
        self._undone = _RevertedPath(after=self._nodes, earlier=self._undone)
        self._nodes = before
        self._preview(ctx)
        return True

    def _pending_step(self, ctx: ToolContext):
        """The step a Redo would put back, or None. Shared by `can_redo_step`
        and `redo_step` so a greyed menu item and the keypress it stands for
        cannot disagree."""
        step = self._undone
        if step is None or self._dragging is not None:
            return None
        if isinstance(step, _RevertedPath):
            return step if self._nodes is not None else None
        if self._nodes is not None:
            return None
        document = ctx.document
        if step.document is not document:
            return None
        # The items rather than their count: undoing one edit and making
        # another restores the count over a different stack.
        if document.history.undo_items() != step.undo_items:
            return None
        return step

    def can_redo_step(self, ctx: ToolContext) -> bool:
        return self._pending_step(ctx) is not None

    def redo_step(self, ctx: ToolContext) -> bool:
        step = self._pending_step(ctx)
        if step is None:
            # Kept when refused: a real Redo taken first can make it usable again.
            return False
        self._undone = step.earlier
        if isinstance(step, _RevertedPath):
            self._drag_log.append(self._nodes)
            self._nodes = step.after
        else:
            self._nodes = step.nodes
            self._layer_uid = step.layer_uid
            self._secondary = step.secondary
            self._initial = False
            self._drag_log = list(step.drag_log)
            self._kind_latch = self.option("nodes")
        self._preview(ctx)
        return True

    def discard_for_step_back(self, ctx: ToolContext) -> None:
        """Drop the curve as `on_cancel` does, recording what a Redo needs to
        bring the whole thing back."""
        record = None
        document = ctx.document
        if self._nodes is not None:
            record = _DiscardedCurve(
                nodes=_released(self._nodes) if self._initial else self._nodes,
                layer_uid=self._layer_uid,
                secondary=self._secondary,
                drag_log=tuple(self._drag_log),
                document=document,
                undo_items=document.history.undo_items(),
                earlier=self._undone,
            )
        self.on_cancel(ctx)
        self._undone = record

    def forget_step_history(self) -> None:
        self._undone = None


__all__ = ["CAP_CHOICES", "STYLE_CHOICES", "LineTool"]
