"""Liquify: a brush that moves pixels instead of painting them.

**One session, one warp.** The first stroke opens a session and the tool is
live from then on, as a released Gradient is. Every stroke edits one
displacement field (`core/liquify.py`), and every write resamples the pixels
from before the session through that field, so however many strokes go in the
image is warped once, from the original. Enter, Finish or a tool switch lands
the session as one history item; Escape puts the layer back as it was.

**The scratch is the session's source and its undo record.** It is opened at
the first stroke and every rect is noted before it is written *and before it
is read*: a tile nobody has noted still holds pre-session pixels, because
every session write is noted first, so noting on read is what lets
`window()` answer for any rect. At the commit the same scratch becomes the
history item.

**Whatever would make earlier and later strokes disagree lands the session
first**: a press on another layer, a press under a different selection, a
press after the palette's transparent index moved, and a Sampling or Edge
change.
Mode, Size, Hardness and Strength change freely between
strokes. The selection is the mask: each dab's strength is multiplied by the
selection's coverage at the node, and writes are clipped to its support, which
matters once the field's nodes are coarser than pixels. Pixels inside the
selection may show content pulled from outside it, as any distortion does.

**Push dabs by distance, the other modes by time.** Push lays a dab every
twentieth of the radius along the pointer's path, each pushed by its own step.
Twirl, Pucker, Bloat and Restore dab on a tick while the button is held,
moving or still, each dab scaled by the time since the last one (capped), so a
slow machine turns as far per second in fewer, larger dabs.

**Mirror copies go in as one dab.** The mirror setting is latched at each
press, and every dab is laid with its mirror images in one call
(`core/liquify.mirror_copies`, `LiquifyField.dabs`), so copies that overlap
near a line add up to a warp that is its own mirror image. Tiling is not
followed: a field that wrapped would need a wrapped read, and none is built.
Each copy is rendered on its own rect, never one rect spanning them all.

**Ctrl+Z while live steps back one stroke** (`core/liquify.FieldSteps`), and
with every stroke stepped back one more discards the empty session, keeping
what a Redo needs to bring the strokes back. A step back with the button held
abandons that drag first, so a later move cannot write into a swapped record.
Steps past the byte budget are dropped oldest first: then a Ctrl+Z says so
and changes nothing, since falling through would discard the whole session.

**Reads off the layer** follow Edge: Transparent where the layer can say so
(truecolour, or an indexed palette with a transparent index), or Clamp, which
repeats the edge pixel and is the only answer a palette with no transparent
index has. An indexed layer always reads one nearest index, so no palette
lookup happens and nothing is quantised.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np

from daubed.core.edges import EdgeBehaviour
from daubed.core.geometry import NO_SYMMETRY, Rect
from daubed.core.history import commands
from daubed.core.history.scratch import CloneScratch, TileScratch, open_scratch
from daubed.core.layer import PixelKind
from daubed.core.liquify import (
    BLOAT,
    NOMINAL_TICK,
    PUCKER,
    PUSH,
    RATE_PER_SECOND,
    RESTORE,
    STEP_BUDGET_BYTES,
    TWIRL_LEFT,
    TWIRL_RIGHT,
    FieldSteps,
    LiquifyField,
    merge_boxes,
    mirror_copies,
)
from daubed.core.stamp import TIP_ROUND, dab_mask
from daubed.core.warp import BILINEAR, NEAREST, SUPERSAMPLE, sample_warp
from daubed.tools.base import ChoiceOption, IntOption, OptionState, Tool, ToolContext
from daubed.tools.paint_options import hardness_option

MODE_OPTION = "mode"
SAMPLING_OPTION = "sampling"
#: Labelled Edge, but not named so: "edge" is the paint tools' Smooth/Stipple.
EDGE_OPTION = "outside"

MODE_CHOICES = (
    (PUSH, "Push"),
    (TWIRL_RIGHT, "Twirl Right"),
    (TWIRL_LEFT, "Twirl Left"),
    (PUCKER, "Pucker"),
    (BLOAT, "Bloat"),
    (RESTORE, "Restore"),
)
MODE_TIP = "What the brush does to the pixels under it."
MODE_TIPS = (
    (PUSH, "Drags the pixels under the brush along with it."),
    (TWIRL_RIGHT, "Turns them clockwise for as long as the button is held."),
    (TWIRL_LEFT, "Turns them anticlockwise for as long as the button is held."),
    (PUCKER, "Pulls them toward the brush centre while the button is held."),
    (BLOAT, "Pushes them away from the brush centre while the button is held."),
    (RESTORE, "Brings back the pixels from before the first Liquify stroke."),
)
SAMPLING_CHOICES = (
    (NEAREST, "Nearest Neighbor"), (BILINEAR, "Bilinear"), (SUPERSAMPLE, "Supersampling"),
)
SAMPLING_TIP = (
    "How moved pixels are read on truecolour. Changing it lands the strokes made so far."
)
SAMPLING_TIPS = (
    (NEAREST, "Copies the nearest source pixel: hard edges and no new colours, "
              "as on indexed images."),
    (BILINEAR, "Blends the nearest 2x2 source pixels: smooth, slightly soft."),
    (SUPERSAMPLE, "Averages four blended samples per pixel to smooth edges further."),
)
INDEXED_SAMPLING_REASON = (
    "Indexed images copy one nearest palette index per pixel, without averaging."
)
EDGE_CHOICES = (
    (EdgeBehaviour.TRANSPARENT.value, "Transparent"),
    (EdgeBehaviour.CLAMP.value, "Clamp"),
)
EDGE_TIP = (
    "What a stroke pulls in from past the layer's edge. Changing it lands the strokes "
    "made so far."
)
EDGE_TIPS = (
    (EdgeBehaviour.TRANSPARENT.value, "Pulls in transparency."),
    (EdgeBehaviour.CLAMP.value, "Repeats the nearest edge pixel, so the edge never opens up."),
)
NO_CLEAR_INDEX_REASON = (
    "This palette has no transparent index, so reads past the edge repeat the edge pixel."
)

#: Larger than the paint tools' cap: the brush has to span what it reshapes.
MAX_SIZE = 256

#: Milliseconds between dabs of a held mode.
TICK_MS = 33
#: The longest gap one tick dab answers for, in seconds: a stall is not a turn.
MAX_TICK_GAP = 0.25
#: Push dabs per radius of travel, and the least spacing in pixels.
PUSH_STEPS_PER_RADIUS = 20
MIN_PUSH_SPACING = 0.5

HINT = "Liquify: Enter lands, Escape discards, Ctrl+Z steps back a stroke."
#: The refusal first: a narrow status bar elides the tail, and keeps the rest
#: on its tooltip.
STEPS_DROPPED = "Earlier Liquify strokes cannot be stepped back. Use Restore, or Escape."


@dataclass
class _Session:
    """One warp in progress: the field, the pixels from before it, and the
    facts every stroke of it has to agree on."""

    document: object
    layer_uid: int
    #: The selection object the session began under; a new one lands it.
    selection: object
    sampling: str
    edge: EdgeBehaviour
    clear_index: int | None
    field: LiquifyField
    scratch: CloneScratch | TileScratch
    steps: FieldSteps


@dataclass(frozen=True)
class _DiscardedSession:
    """A session a Ctrl+Z discarded once every stroke was stepped back, kept
    so a Redo can bring the strokes back. `undo_items` is what the restore is
    checked against: an edit made or undone since belongs to the document."""

    session: _Session
    undo_items: tuple


class LiquifyTool(Tool):
    """Push, twirl, pucker and bloat pixels; live until Finish."""

    name = "liquify"
    title = "Liquify"

    #: The selection holds pixels in place; landing a warp does not end it.
    deselects_on_commit = False
    tick_interval_ms = TICK_MS
    #: The outline shows at each mirror copy, and at no tile copy.
    footprint_follows_tiling = False

    def __init__(self) -> None:
        super().__init__()
        self._session: _Session | None = None
        self._undone: _DiscardedSession | None = None
        #: True from a press until its release, a commit or a step back.
        self._down = False
        #: Where the last dab left the brush, in pixel-edge coordinates.
        self._at: tuple[float, float] | None = None
        #: The pointer's latest position, which a tick dabs at.
        self._pointer: tuple[float, float] | None = None
        #: The image pixel `_pointer` was taken at, to tell a re-aimed tick.
        self._cell: tuple[int, int] | None = None
        self._mode = PUSH
        #: The mirror setting, latched at the press as a stroke tool's is.
        self._symmetry = NO_SYMMETRY
        self._radius = 1.0
        self._strength = 0.5
        self._hardness = 0.5
        self._last_tick = 0.0
        #: Seconds, monotonic. An attribute so a test can stand in for it.
        self.clock = time.monotonic
        #: Bytes of step-back records a session keeps; a test shrinks it.
        self.step_budget = STEP_BUDGET_BYTES

    @property
    def is_live(self) -> bool:
        return self._session is not None

    def options_schema(self) -> tuple[IntOption | ChoiceOption, ...]:
        return (
            ChoiceOption(
                name=MODE_OPTION,
                label="Mode",
                choices=MODE_CHOICES,
                default=PUSH,
                tip=MODE_TIP,
                tips=MODE_TIPS,
            ),
            IntOption(
                name="size",
                label="Size",
                minimum=1,
                maximum=MAX_SIZE,
                default=31,
                suffix=" px",
                tip="Brush width, in pixels.",
            ),
            hardness_option(50),
            IntOption(
                name="strength",
                label="Strength",
                minimum=1,
                maximum=100,
                slider=True,
                default=50,
                suffix=" %",
                tip="How far one pass of the brush moves the pixels under it.",
            ),
            ChoiceOption(
                name=SAMPLING_OPTION,
                label="Sampling",
                choices=SAMPLING_CHOICES,
                default=NEAREST,
                tip=SAMPLING_TIP,
                tips=SAMPLING_TIPS,
            ),
            ChoiceOption(
                name=EDGE_OPTION,
                label="Edge",
                choices=EDGE_CHOICES,
                default=EdgeBehaviour.TRANSPARENT.value,
                tip=EDGE_TIP,
                tips=EDGE_TIPS,
            ),
        )

    def effective_sampling(self, document) -> str:
        """`sampling` as a write will use it: Nearest on an indexed document."""
        if document is not None and document.kind is PixelKind.INDEX8:
            return NEAREST
        return self.option(SAMPLING_OPTION)

    @staticmethod
    def _has_no_clear_index(document) -> bool:
        return (
            document is not None
            and document.kind is PixelKind.INDEX8
            and (document.palette is None or document.palette.transparent_index is None)
        )

    def option_state(self, name: str, document=None) -> OptionState:
        if (
            name == SAMPLING_OPTION
            and document is not None
            and document.kind is PixelKind.INDEX8
        ):
            return OptionState(enabled=False, value=NEAREST, reason=INDEXED_SAMPLING_REASON)
        if name == EDGE_OPTION and self._has_no_clear_index(document):
            return OptionState(
                enabled=False, value=EdgeBehaviour.CLAMP.value, reason=NO_CLEAR_INDEX_REASON
            )
        return super().option_state(name, document)

    def footprint(self, ctx: ToolContext) -> np.ndarray | None:
        return dab_mask(max(1, int(self.option("size"))), TIP_ROUND)

    # ------------------------------------------------------------------
    # Pointer handling
    # ------------------------------------------------------------------

    @staticmethod
    def _centre(ctx: ToolContext, x: int, y: int) -> tuple[float, float]:
        """The brush centre in pixel-edge coordinates: the middle of the
        screen pixel under the pointer, or of the image pixel without one."""
        if ctx.pointer is None:
            return x + 0.5, y + 0.5
        half = 0.5 / ctx.scale
        return ctx.pointer.x + half, ctx.pointer.y + half

    def on_press(self, ctx: ToolContext, x: int, y: int, modifiers=0) -> None:
        # A release that never arrived: that stroke ends here, as its own step.
        self._end_stroke()
        session = self._session
        if session is not None and (
            ctx.document is not session.document
            or ctx.layer.uid != session.layer_uid
            or ctx.document.selection is not session.selection
            # A palette edit moved or removed the transparent index.
            or self._reads(ctx.document, ctx.layer) != (session.edge, session.clear_index)
        ):
            self.commit(ctx)
        if not ctx.check_paint():
            return
        if self._session is None:
            self._begin_session(ctx)
        session = self._session

        self._mode = self.option(MODE_OPTION)
        # Never under one node: a smaller brush could fall between them.
        self._radius = max(int(self.option("size")) / 2.0, float(session.field.cell))
        self._strength = int(self.option("strength")) / 100.0
        self._hardness = int(self.option("hardness")) / 100.0
        self._symmetry = ctx.symmetry
        self._at = self._pointer = self._centre(ctx, x, y)
        self._cell = (x, y)
        self._last_tick = self.clock()
        self._down = True
        session.steps.begin()
        if self._mode != PUSH:
            self._held_dab(ctx, NOMINAL_TICK)

    def on_move(self, ctx: ToolContext, x: int, y: int, modifiers=0) -> None:
        session = self._session
        if not self._down or session is None:
            return
        self._pointer = self._centre(ctx, x, y)
        self._cell = (x, y)
        if self._mode != PUSH:
            return
        spacing = max(self._radius / PUSH_STEPS_PER_RADIUS, MIN_PUSH_SPACING)
        boxes = []
        ax, ay = self._at
        tx, ty = self._pointer
        # Each dab sits where the brush was and is pushed by its own step. The
        # walk chases the pointer, so a remainder under one step waits for it.
        while (gap := math.hypot(tx - ax, ty - ay)) >= spacing:
            sx, sy = (tx - ax) / gap * spacing, (ty - ay) / gap * spacing
            boxes += self._dab(session, (ax, ay), PUSH, (sx, sy))
            ax, ay = ax + sx, ay + sy
        self._at = (ax, ay)
        self._render_boxes(ctx, session, boxes)

    def on_tick(self, ctx: ToolContext, x: int, y: int, modifiers=0) -> None:
        if not self._down or self._session is None or self._mode == PUSH:
            return
        if (x, y) != self._cell:
            # The view moved under a still pointer (a pan mid-stroke): no move
            # reported it, so the tick's own position is the one to dab at.
            self._pointer, self._cell = (x + 0.5, y + 0.5), (x, y)
        now = self.clock()
        elapsed = min(max(now - self._last_tick, 0.0), MAX_TICK_GAP)
        self._last_tick = now
        if elapsed > 0.0:
            self._held_dab(ctx, elapsed)

    def on_release(self, ctx: ToolContext, x: int, y: int, modifiers=0) -> None:
        self._end_stroke()

    def _held_dab(self, ctx: ToolContext, seconds: float) -> None:
        session = self._session
        rate = RATE_PER_SECOND[self._mode] * seconds
        boxes = self._dab(session, self._pointer, self._mode, (0.0, 0.0), rate)
        self._render_boxes(ctx, session, boxes)

    def _dab(self, session: _Session, centre, mode: str, delta, rate=None) -> list:
        """One dab and its mirror images; the node boxes written."""
        copies = [(centre, mode, delta)]
        if self._symmetry.horizontal or self._symmetry.vertical:
            copies = mirror_copies(centre, mode, delta, session.document.size, self._symmetry)
        return session.field.dabs(
            copies, self._radius, self._strength,
            hardness=self._hardness, weight=self._weight(session), rate=rate,
        )

    def _end_stroke(self) -> None:
        self._down = False
        if self._session is not None:
            self._session.steps.close()

    # ------------------------------------------------------------------
    # The session
    # ------------------------------------------------------------------

    def _reads(self, document, layer) -> tuple[EdgeBehaviour, int | None]:
        """How a read off the layer answers: the edge rule and the clear index.
        Transparent needs somewhere to read it from, so a palette with no
        transparent index repeats the edge whatever Edge says."""
        indexed = layer.kind is PixelKind.INDEX8
        clear_index = None
        if indexed and document.palette is not None:
            clear_index = document.palette.transparent_index
        # Must agree with `_has_no_clear_index`, which greys Edge at Clamp.
        can_clear = not indexed or clear_index is not None
        edge = EdgeBehaviour(self.option(EDGE_OPTION))
        return (edge if can_clear else EdgeBehaviour.CLAMP), clear_index

    def _begin_session(self, ctx: ToolContext) -> None:
        document, layer = ctx.document, ctx.layer
        edge, clear_index = self._reads(document, layer)
        field = LiquifyField(layer.size)
        self._session = _Session(
            document=document,
            layer_uid=layer.uid,
            selection=document.selection,
            sampling=self.effective_sampling(document),
            edge=edge,
            clear_index=clear_index,
            field=field,
            scratch=open_scratch(layer),
            steps=FieldSteps(field, budget=self.step_budget),
        )
        self._undone = None
        ctx.show_hint(HINT)

    def _drop_session(self, ctx: ToolContext) -> None:
        self._down = False
        self._session = None
        ctx.show_hint("")

    @staticmethod
    def _layer(session: _Session):
        """The session's layer, or None once it is gone from its document."""
        index = session.document.layer_index_by_uid(session.layer_uid)
        return None if index is None else session.document.layers[index]

    @staticmethod
    def _weight(session: _Session):
        """The selection's coverage at each node of a box, for `dab`."""
        selection = session.selection
        if selection is None:
            return None
        field = session.field
        cell, size = field.cell, field.size

        def weight(box):
            i0, j0, i1, j1 = box
            # A node past the layer's edge answers for the edge pixel.
            xs = np.minimum(np.arange(i0, i1 + 1) * cell, size.w - 1)
            ys = np.minimum(np.arange(j0, j1 + 1) * cell, size.h - 1)
            rect = Rect.from_bounds(int(xs[0]), int(ys[0]), int(xs[-1]) + 1, int(ys[-1]) + 1)
            coverage = selection.coverage_window(rect)
            if coverage is None:
                return None
            return coverage[np.ix_(ys - rect.y, xs - rect.x)] / 255.0

        return weight

    @staticmethod
    def _support(session: _Session, rect: Rect) -> np.ndarray | None:
        """Where in `rect` the selection lets a write land; None for all of it."""
        selection = session.selection
        if selection is None:
            return None
        if selection.coverage is not None:
            return selection.coverage_window(rect) > 0
        return selection.window(rect)

    def _render_boxes(self, ctx: ToolContext, session: _Session, boxes) -> None:
        # One rect per group of overlapping boxes: mirror copies far apart
        # are rendered apart, not as the span between them.
        field = session.field
        self._render(ctx, session, [field.pixel_rect(box) for box in merge_boxes(boxes)])

    def _render(self, ctx: ToolContext, session: _Session, rects) -> None:
        """Resample each rect from the session's source through the field."""
        layer = self._layer(session)
        if layer is None:
            return
        field, scratch = session.field, session.scratch
        cell, size = field.cell, field.size
        # Supersampling's quarter-pixel taps blend in one node further out: the
        # pixel on a node beside a changed one changes too, and reads past it.
        reach = 1 if session.sampling == SUPERSAMPLE and cell > 1 else 0
        whole = Rect(0, 0, size.w, size.h)
        wrote = []
        for rect in rects:
            if rect.is_empty:
                continue
            if reach:
                rect = rect.expanded(1).intersect(whole)
            # Every read lies within the rect grown by the extremes of the
            # nodes that reach it, plus a pixel for the bilinear taps. Clamped
            # rather than intersected, so a box wholly off the layer becomes
            # its nearest edge row or column and the source is never empty.
            i0, j0 = max(rect.x // cell - reach, 0), max(rect.y // cell - reach, 0)
            i1 = min(-(-(rect.right - 1) // cell) + reach, field.w - 1)
            j1 = min(-(-(rect.bottom - 1) // cell) + reach, field.h - 1)
            block = field.d[:, j0 : j1 + 1, i0 : i1 + 1]
            left = min(max(rect.x + math.floor(float(block[0].min())) - 1, 0), size.w - 1)
            top = min(max(rect.y + math.floor(float(block[1].min())) - 1, 0), size.h - 1)
            right = min(max(rect.right + math.ceil(float(block[0].max())) + 1, left + 1), size.w)
            bottom = min(max(rect.bottom + math.ceil(float(block[1].max())) + 1, top + 1), size.h)
            crop = Rect.from_bounds(left, top, right, bottom)
            scratch.note(rect)
            scratch.note(crop)
            out = sample_warp(
                scratch.window(crop), rect, field.mapper((crop.x, crop.y)),
                sampling=session.sampling, edge=session.edge,
                clear_index=session.clear_index, origin=(crop.x, crop.y),
            )
            support = self._support(session, rect)
            window = layer.pixels[rect.slices()]
            if support is None:
                window[...] = out
            else:
                window[support] = out[support]
            wrote.append(rect)
        if wrote:
            # One touch after the last write, then one invalidate per rect.
            layer.touch()
            for rect in wrote:
                ctx.invalidate(rect, layer)

    # ------------------------------------------------------------------
    # Ending
    # ------------------------------------------------------------------

    def commit(self, ctx: ToolContext) -> None:
        """Land the session as one history item. Safe with nothing held."""
        session = self._session
        if session is None:
            return
        self._end_stroke()
        # Locked or hidden since the first stroke, it lands all the same: the
        # strokes are in the layer already and a refused press added none.
        self._drop_session(ctx)
        document = session.document
        index = document.layer_index_by_uid(session.layer_uid)
        if index is None:
            return
        scratch = session.scratch
        # A clone records even when nothing changed, so that case is asked
        # here. A tile scratch finds it out itself, tile by tile.
        if isinstance(scratch, CloneScratch) and np.array_equal(
            document.layers[index].pixels, scratch.before.pixels
        ):
            return
        commands.record_pixel_edit(document, scratch, index, description="Liquify")

    def on_cancel(self, ctx: ToolContext) -> None:
        """Escape: the layer goes back to what it was before the session."""
        session = self._session
        if session is None:
            return
        self._end_stroke()
        self._drop_session(ctx)
        self._restore(ctx, session)

    def _restore(self, ctx: ToolContext, session: _Session) -> None:
        layer = self._layer(session)
        if layer is None:
            return
        rect = session.scratch.restore(layer)
        if rect is not None:
            layer.touch()
            ctx.invalidate(rect, layer)

    def options_changed(self, ctx: ToolContext) -> None:
        """A Sampling or Edge change lands the strokes made under the old one.
        Fired for colours and size keys too, so it compares before it commits."""
        session = self._session
        if session is None:
            return
        layer = self._layer(session)
        if self.effective_sampling(session.document) != session.sampling or (
            layer is not None and self._reads(session.document, layer)[0] != session.edge
        ):
            self.commit(ctx)

    # ------------------------------------------------------------------
    # Ctrl+Z while live
    # ------------------------------------------------------------------

    def undo_step(self, ctx: ToolContext) -> bool:
        session = self._session
        if session is None:
            return False
        # Mid-drag, the drag is the step: it ends here and is what goes back.
        self._end_stroke()
        if not ctx.check_latched(session.layer_uid):
            return True
        rects = session.steps.undo()
        if rects is None:
            if session.steps.dropped:
                ctx.show_status(STEPS_DROPPED)
                return True
            return False
        self._render(ctx, session, rects)
        return True

    def _pending_session(self, ctx: ToolContext) -> _DiscardedSession | None:
        """The discarded session a Redo would bring back, or None."""
        record = self._undone
        if record is None or self._session is not None:
            return None
        session = record.session
        layer = self._layer(session)
        if ctx.document is not session.document or layer is None:
            return None
        if session.document.selection is not session.selection:
            return None
        # Sampling or the palette changed while no session was there to land:
        # brought back, its strokes would disagree with the next one.
        if self.effective_sampling(session.document) != session.sampling:
            return None
        if self._reads(session.document, layer) != (session.edge, session.clear_index):
            return None
        if session.document.history.undo_items() != record.undo_items:
            return None
        return record if session.steps.can_redo else None

    def can_redo_step(self, ctx: ToolContext) -> bool:
        if self._down:
            return False
        if self._session is not None:
            return self._session.steps.can_redo
        return self._pending_session(ctx) is not None

    def redo_step(self, ctx: ToolContext) -> bool:
        if self._down:
            return False
        session = self._session
        if session is None:
            record = self._pending_session(ctx)
            if record is None:
                # Kept when refused: a real Redo taken first can make it fit again.
                return False
            session = record.session
        elif not session.steps.can_redo:
            return False
        if not ctx.check_latched(session.layer_uid):
            return True
        if self._session is None:
            self._session = session
            self._undone = None
            ctx.show_hint(HINT)
        self._render(ctx, session, session.steps.redo())
        return True

    def discard_for_step_back(self, ctx: ToolContext) -> None:
        """Drop the session as `on_cancel` does, keeping it for a Redo."""
        session = self._session
        if session is None:
            return
        self._end_stroke()
        record = _DiscardedSession(
            session=session, undo_items=session.document.history.undo_items()
        )
        self.on_cancel(ctx)
        self._undone = record

    def forget_step_history(self) -> None:
        self._undone = None


__all__ = ["LiquifyTool", "MAX_SIZE"]
