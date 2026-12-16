"""The canvas: a QGraphicsView showing one document, with zoom, pan and a
pixel grid.

Two classes, split along the line Qt draws for you:

- `CanvasItem` is the thing in the scene. It paints (the checkerboard, the
  composited image, the extent outline, the pixel grid) and owns no state
  beyond what it needs to paint.
- `CanvasWidget` is the view. It owns the zoom ladder, the scroll position,
  the input handling, and the compositor.

**The item holds the compositor, not a QImage.** `composite()`'s return value
is valid only within the call that asked for it (see `render/buffers.py`), so
`paint()` calls it and uses the result immediately. A cached QImage that
outlives a buffer reallocation reads freed memory, and it renders garbage
rather than crashing.

Bugs in an earlier prototype of this view, avoided here rather
than inherited: a horizontal trackpad tilt (`angleDelta().y() == 0`) treated as
zoom-out; the zoom clamp returning instead of clamping; a mouse-move handler
returning before `super()` and so breaking anchoring; no resize handling, so
content shifts when the window changes size; and `scene().clear()` leaving
dangling Python references to deleted C++ objects, which is a PyQt segfault
class.
"""

from __future__ import annotations

import dataclasses
import math
from fractions import Fraction

import numpy as np
from PyQt5.QtCore import (
    QCoreApplication,
    QEvent,
    QLineF,
    QObject,
    QPoint,
    QPointF,
    QRect,
    QRectF,
    Qt,
    QTimer,
    pyqtSignal,
)
from PyQt5.QtGui import (
    QBrush,
    QColor,
    QImage,
    QKeySequence,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPalette,
    QPen,
    QPixmap,
    QPolygonF,
    QTransform,
)
from PyQt5.QtWidgets import (
    QApplication,
    QGraphicsItem,
    QGraphicsRectItem,
    QGraphicsScene,
    QGraphicsView,
)

from daubed import perf_trace
from daubed.core.clipboard import fade_by_coverage
from daubed.core.document import Document
from daubed.core.geometry import (
    MAX_SYMMETRY_COPIES,
    NO_SYMMETRY,
    MirrorAxes,
    Rect,
    Size,
    Symmetry,
    symmetry_copies,
)
from daubed.core.layer import PixelKind
from daubed.core.palette_view import as_remap, display_lut, display_palette
from daubed.core.preview import (
    LayersPreview,
    WindowPreview,
    previewed_indices,
    previewed_window,
)
from daubed.core.progress import Cancelled, CancelToken
from daubed.core.reference import ReferencePlacement, ReferenceSize, fitted_rect
from daubed.core.transform import (
    ROTATION_GRIP_PX,
    ROTATION_STALK_PX,
    PointF,
    handle_extent,
    rotation_handle,
    stalk_length,
)
from daubed.render.ants import reduce_max, trace_local
from daubed.render.buffers import ArgbBuffer, pack_premultiplied
from daubed.render.compositor import PERF_OWN, DocumentCompositor
from daubed.render.frame_view import (
    FUTURE_TINT,
    PAST_TINT,
    FrameViewCache,
    OnionSkin,
    falloff,
    onion_neighbours,
    playback_distances,
)
from daubed.render.ruler_ticks import RULER_STEP_SERIES
from daubed.render.viewport import (
    ANTS_WINDOW_MARGIN,
    ANTS_WINDOW_TILE,
    FRACTIONAL_STEPS,
    PIXEL_ASPECT_SQUARE,
    ZOOM_STEPS,
    ZoomLadder,
    axis_factors,
    cell_window,
    displayed_size,
    largest_fitting,
    overscroll_margin,
    row_prescale,
    tile_origins,
    tiled_extent,
    trace_reduction,
)
from daubed.tools import text_edit
from daubed.tools.base import (
    MOD_ALT,
    MOD_CONSTRAIN,
    MOD_CTRL,
    MOD_DRAGGED,
    MOD_SECONDARY,
    MOD_SHIFT,
)
from daubed.ui import preview_worker, themes
from daubed.ui.canvas_rulers import RulerCorner, RulerWidget, ruler_thickness
from daubed.ui.tool_cursor import tool_cursor

# ----------------------------------------------------------------------
# Painting constants
# ----------------------------------------------------------------------

#: Transparency checkerboard cell, in device pixels. **Fixed on screen: the
#: cell never scales with the image and never aligns to the pixel grid.**
#:
#: This went back and forth twice, so the reasoning is worth keeping.
#:
#: It started screen-fixed. That looked wrong at 10x, where image pixels are 10
#: device px against an 8 px cell, so every transparent pixel clipped the
#: checkerboard into 1-, 2-, 4-, 6-, 7- and 9-px fragments, reported as
#: "pixels look uneven, non-square".
#:
#: The fix was to snap the cell to a whole number of image pixels. That removed
#: the fragments and introduced a worse problem: a checkerboard sharing the
#: image's scale and grid **reads as part of the image**, because nothing
#: distinguishes it any more.
#:
#: So: screen-fixed, deliberately, and the fragments are accepted. What makes it
#: unmistakable is *motion*: being anchored to the viewport, it visibly stays
#: put while the image slides over it when you pan or zoom, which no image
#: content ever does. Photoshop and GIMP both work this way. The contrast is
#: also pulled in from the original 0xCC, so a stray fragment reads as
#: background rather than as a pixel.
#:
#: This is only safe because the view repaints in full (see
#: `FullViewportUpdate` in CanvasWidget.__init__). A viewport-anchored pattern
#: under Qt's default blit-on-scroll is what caused the smearing bug.
#: The theme's own colours (backdrop, checker, pixel grid, extent outline,
#: selection wash) picked in Preferences > Theme. System and Light carry
#: identical canvas colours (`themes.LIGHT_CANVAS`); only the chrome differs
#: between them. See `themes.py` for the values and the reasoning behind
#: each: mid-grey neutrality for the backdrop, the checker's screen-fixed
#: behaviour below is a `CHECKER_SIZE` question rather than a colour one, and
#: the pixel-grid/wash alphas are shared across every theme because the
#: ink-coverage arithmetic they answer to is sign-independent: a theme
#: picks the contrast *direction*, never the alpha.
CHECKER_SIZE = 8
CHECKER_LIGHT = themes.LIGHT_CANVAS.checker_light
CHECKER_DARK = themes.LIGHT_CANVAS.checker_dark

#: A cosmetic 1px line marking the true image extent, so the edge of a sprite
#: with transparent margins is visible at all.
EXTENT_OUTLINE = themes.LIGHT_CANVAS.extent_outline

#: How far outside the image the extent outline's frame reaches, in **scene**
#: units, which `boundingRect` always carries because the outline is always
#: drawn.
#:
#: The frame is one device pixel wide and sits just outside the image on all
#: four sides, never on it. Stroked on the boundary instead, it darkened the
#: image's own first row and column to 0.623 of their value at every zoom, and
#: its last ones wherever the scaled size is fractional: measured at dpr 1 and
#: 2 on every ladder step up to 16x.
#:
#: Sized as `SELECTION_OVERLAY_MARGIN` below is, for the same contract, and
#: then doubled: one device pixel at the zoom ladder's smallest scale of 1/32
#: is 32 scene units, and `boundingRect` is asked without knowing the zoom.
#: The second 32 is the fill's own overhang there. Below 1:1 the image is
#: drawn through a proxy never narrower than one logical pixel, so a 1 px
#: image covers 32 units and the frame sits a pixel past that: 63 measured.
EXTENT_OUTLINE_MARGIN = 64.0

#: **This constant only means anything alongside the pixel-grid alpha in
#: `themes.py`, and both are retune-on-first-look**: they were derived from
#: ink-coverage arithmetic, not from looking at a screen.
#:
#: A 1px line drawn over an N-device-pixel cell is 1/N of that cell's ink if
#: the pen is opaque: 25% at 400%, 12.5% at 800%. That arithmetic is what
#: argued for a threshold of 800%, but 400% is where sprite work starts, so a
#: threshold that hides the grid there is self-defeating. Pairing 400% with a
#: 25%-alpha pen puts effective ink at 400% near 6%, which is a grid you can
#: see without it competing with the image.
PIXEL_GRID_MIN_SCALE = 4.0
PIXEL_GRID_ALPHA = themes.PIXEL_GRID_ALPHA
PIXEL_GRID_COLOUR = themes.LIGHT_CANVAS.pixel_grid

#: Below this many device pixels along an image pixel's long side (its height
#: when tall, its width when wide), a pixel aspect draws hard uneven rows or
#: columns rather than blended joins even under "auto". At 1.2 or 2.4 device
#: rows per image row (100% and 200% at dpr 1 and 6/5) the blend is wide
#: enough that some image rows never show their own colour, one in five at
#: 100%, and a one-pixel line losing its colour is worse than a row one pixel
#: taller. The argument is about device pixels per image pixel along the
#: stretched axis, so it holds for columns unchanged.
SHARP_ROWS_MIN_DEVICE_PX = 3

#: The short side's floor for sharp rows or columns when it is fractional.
#: Enlarged to the next whole number and shrunk back, a side under this blends
#: across more than the one device pixel at each join (1.25 enlarges to 2 and
#: shrinks by 0.625). At 6/5 it never binds: a long side of 3 has a short one
#: of 2.5. A longer shape (160x200's 3/5 included) on a fractional devicePixelRatio
#: reaches it: 3/5 at 100% and dpr 2.25 has 3.75 device columns and 2.25 rows.
SHARP_SHORT_SIDE_MIN_DEVICE_PX = 2.5

#: Below this on-screen interval, in device pixels, the tiling lattice lines
#: on that axis are not drawn: ant lines that close together hide the image.
LATTICE_MIN_DEVICE_PX = 8

#: Backdrop behind everything, outside the image extent.
CANVAS_BACKDROP = themes.LIGHT_CANVAS.backdrop

#: Marching ants: a solid dark hairline with a dashed light one over it.
#:
#: **Two pens rather than one, because one colour cannot work.** A selection
#: sits over arbitrary image content, and a single-colour outline disappears
#: wherever the image happens to match it, which on sprite work is most
#: often the black outline the user is trying to select around. The pair is
#: visible against anything, and it is what every editor draws for the same
#: reason.
#:
#: Both are cosmetic (width 0), so the outline is exactly one device pixel at
#: any zoom, the pixel grid's idiom. The dash lengths are therefore in device
#: pixels too, which is what keeps the ants the same size on screen at 100% and
#: at 1600% instead of growing into stripes.
SELECTION_ANT_DARK = QColor(0x00, 0x00, 0x00)
SELECTION_ANT_LIGHT = QColor(0xFF, 0xFF, 0xFF)
SELECTION_ANT_DASH = 4

#: Translucent fill inside the selection, under the outline.
#:
#: **On by default, because an outline alone is not enough.** Hands-on: the
#: committed selection reads fine, but the band during a drag was reported as
#: "nearly unnoticeable": a single hairline against arbitrary image content
#: at whatever zoom the user is at. A faint wash over the interior says which
#: side of the line is selected, which an outline can only imply.
#:
#: The alpha (`themes.SELECTION_SHADE_ALPHA`) is a **retune-on-first-look**,
#: the pairing the pixel grid's constants were: light enough not to shift the
#: apparent colour of the pixels under it, strong enough to see on a
#: mid-grey, true for every theme, since the wash colour does not itself
#: change between them (`themes.py`'s `CanvasColours.selection_wash` is
#: `themes.LIGHT_CANVAS`'s value here only as the module-level default;
#: `MainWindow._apply_selection_shade` always overrides it with the stored
#: preference, or the default below with none). Neutral white rather than a
#: tint, so it does not compete with coloured artwork; the colour is a
#: setting for anyone whose work it does fight.
SELECTION_SHADE_ALPHA = themes.SELECTION_SHADE_ALPHA
SELECTION_SHADE_COLOUR = themes.LIGHT_CANVAS.selection_wash

#: The band during a drag, before release.
#:
#: **Same two-pen outline as the committed selection, just not animated.** It
#: started as one translucent white pen, on the reasoning that an uncommitted
#: band should read as provisional, which it did, to the point of being hard
#: to see at all. Provisional is carried by the *stillness* instead: the ants
#: crawl, the band does not. That is the checkerboard's lesson again, that
#: motion is what distinguishes an overlay, not colour.
SELECTION_PREVIEW_SHADE_ALPHA = 24

#: How far outside the image extent an overlay may paint, in **scene** units.
#:
#: A selection outline is drawn *on* the boundary, so a selection touching the
#: image edge puts its right and bottom hairlines one device pixel past the
#: last image pixel. Measured, not assumed: at 1:1 a 16x16 image occupying
#: device columns 185..200 draws its selection at columns 185 and **201**.
#:
#: **This margin fixes no defect that is observable today, and that was worth
#: measuring rather than believing.** The expectation going in was that Qt
#: clips an item to its `boundingRect`, so an edge-touching selection would
#: lose that outer hairline. A positive control (reverting `boundingRect` to
#: exactly the image rect) puts the ink at column 201 either way, under all
#: three of Full, Minimal and BoundingRect viewport update modes.
#:
#: It stays because Qt's contract is that an item does not paint outside the
#: rect it declares, and an item that does is relying on behaviour Qt does not
#: promise: the artifacts are stale pixels left in the margin, which appear
#: when something changes the update mode rather than when this code changes.
#: `test_the_item_never_paints_outside_its_own_bounding_rect` is what holds it
#: to the contract, since no rendering test can.
#:
#: The size is the worst case, because `boundingRect` is asked in scene
#: coordinates without knowing the zoom. A hairline reaches one device pixel
#: past the boundary, and one device pixel at the zoom ladder's smallest scale
#: of 1/32 is **32 scene units**, so that is the number. A first pass used
#: 16, reasoning from half a hairline; the contract test below rejected it,
#: which is the whole reason that test asserts the reach rather than the
#: constant. Being generous costs a larger repaint region and nothing else.
SELECTION_OVERLAY_MARGIN = 32.0

#: Width of the selection-bounds frame's dark backing pen, in device pixels.
#: A hairline alone disappears over pale artwork, and the ants it replaces are
#: suppressed while it is up, so it has no second cue to fall back on.
TRANSFORM_FRAME_PEN_PX = 3

#: Side of a resize handle, in device pixels. Odd, so it centres exactly on the
#: point it marks instead of sitting half a pixel off it.
TRANSFORM_HANDLE_PX = 7

#: The frame's own overlay margin, in scene units, and larger than the
#: selection's for a stated reason rather than for safety's sake.
#: `SELECTION_OVERLAY_MARGIN` above is sized for a hairline, which reaches one
#: device pixel past the line it traces. The frame reaches much further: the
#: rotation grip sits a whole stalk beyond the top edge and is itself as wide as
#: a resize handle. Same arithmetic as that constant (worst case in device
#: pixels, times the scene units a device pixel is worth at the ladder's
#: coarsest 1/32 step), and applied on all four sides, since a rotated or
#: flipped frame can put the stalk on any of them.
#:
#: **It is much larger than it looks like it should be, and that costs nothing
#: the user can see.** It is the worst case at the coarsest zoom, because
#: `boundingRect` is asked in scene coordinates without knowing the current
#: one. What it does *not* touch is the scrollable area: `_update_scene_rect`
#: derives that from `image_size` and the viewport, so the scrollbars do not
#: move when the frame goes up. And the view repaints its whole viewport by
#: policy, so a wider declared rect does not widen a repaint either.
TRANSFORM_FRAME_MARGIN = (
    ROTATION_STALK_PX + ROTATION_GRIP_PX / 2.0 + 1.0
) * SELECTION_OVERLAY_MARGIN

#: `Tool.cursor_at`'s semantic names to Qt's shapes. **The mapping lives here
#: because it is the Qt half of that seam**: `tools/` is Qt-free, so a tool says
#: what the pointer means and this is the only place that knows what a
#: `CursorShape` is. An unknown name resolves to nothing rather than raising:
#: a tool naming a cursor this build has never heard of should show the ordinary
#: pointer, not crash the hover path.
#:
#: `SizeFDiagCursor` is the "\" diagonal and `SizeBDiagCursor` the "/" one,
#: which is worth writing down: the letters name Qt's *back* and *forward* slash
#: rather than a compass direction, and getting them the wrong way round
#: produces cursors that are subtly and consistently wrong.
TOOL_CURSORS = {
    "move": Qt.SizeAllCursor,
    "resize-ns": Qt.SizeVerCursor,
    "resize-ew": Qt.SizeHorCursor,
    "resize-nwse": Qt.SizeFDiagCursor,
    "resize-nesw": Qt.SizeBDiagCursor,
    # Qt ships no rotate cursor. The open hand is the nearest thing it has that
    # reads as "take hold of this and turn it" rather than as "click" or
    # "place a point", which is what the other candidates say.
    "rotate": Qt.OpenHandCursor,
    # A copying tool with nothing to copy from yet.
    "no-source": Qt.ForbiddenCursor,
    # The Pan tool at rest; the pan itself shows the closed hand.
    "grab": Qt.OpenHandCursor,
    # Over the Text tool's box while typing, where a click places the caret.
    "text": Qt.IBeamCursor,
}


def _text_move(unit: str, direction: int, extend: bool = False) -> text_edit.TextEdit:
    return text_edit.TextEdit(text_edit.MOVE, unit=unit, direction=direction, extend=extend)


#: The standard sequences a typing tool takes, in match order, each with the
#: edit it means. Through `QKeyEvent.matches`, so the platform decides which
#: keys are a word move or a select-all; Paste is `_text_edit_for`'s own,
#: since it reads the clipboard. Undo and Redo are absent on purpose: the
#: window's Undo reaches the tool's typing steps itself.
_TEXT_EDIT_KEYS = (
    (QKeySequence.SelectAll, text_edit.TextEdit(text_edit.SELECT_ALL)),
    (QKeySequence.Copy, text_edit.TextEdit(text_edit.COPY)),
    (QKeySequence.Cut, text_edit.TextEdit(text_edit.CUT)),
    (QKeySequence.DeleteStartOfWord, text_edit.TextEdit(text_edit.BACKSPACE, unit=text_edit.WORD)),
    (QKeySequence.DeleteEndOfWord, text_edit.TextEdit(text_edit.DELETE, unit=text_edit.WORD)),
    (QKeySequence.Delete, text_edit.TextEdit(text_edit.DELETE)),
    (QKeySequence.InsertParagraphSeparator, text_edit.TextEdit(text_edit.INSERT, text="\n")),
    (QKeySequence.InsertLineSeparator, text_edit.TextEdit(text_edit.INSERT, text="\n")),
    (QKeySequence.MoveToNextChar, _text_move(text_edit.CHAR, 1)),
    (QKeySequence.MoveToPreviousChar, _text_move(text_edit.CHAR, -1)),
    (QKeySequence.SelectNextChar, _text_move(text_edit.CHAR, 1, True)),
    (QKeySequence.SelectPreviousChar, _text_move(text_edit.CHAR, -1, True)),
    (QKeySequence.MoveToNextWord, _text_move(text_edit.WORD, 1)),
    (QKeySequence.MoveToPreviousWord, _text_move(text_edit.WORD, -1)),
    (QKeySequence.SelectNextWord, _text_move(text_edit.WORD, 1, True)),
    (QKeySequence.SelectPreviousWord, _text_move(text_edit.WORD, -1, True)),
    (QKeySequence.MoveToStartOfLine, _text_move(text_edit.LINE, -1)),
    (QKeySequence.MoveToEndOfLine, _text_move(text_edit.LINE, 1)),
    (QKeySequence.SelectStartOfLine, _text_move(text_edit.LINE, -1, True)),
    (QKeySequence.SelectEndOfLine, _text_move(text_edit.LINE, 1, True)),
    (QKeySequence.MoveToStartOfDocument, _text_move(text_edit.DOCUMENT, -1)),
    (QKeySequence.MoveToEndOfDocument, _text_move(text_edit.DOCUMENT, 1)),
    (QKeySequence.SelectStartOfDocument, _text_move(text_edit.DOCUMENT, -1, True)),
    (QKeySequence.SelectEndOfDocument, _text_move(text_edit.DOCUMENT, 1, True)),
    (QKeySequence.MoveToNextLine, _text_move(text_edit.VERTICAL, 1)),
    (QKeySequence.MoveToPreviousLine, _text_move(text_edit.VERTICAL, -1)),
    (QKeySequence.SelectNextLine, _text_move(text_edit.VERTICAL, 1, True)),
    (QKeySequence.SelectPreviousLine, _text_move(text_edit.VERTICAL, -1, True)),
)

#: Milliseconds between ant steps, and device pixels moved per step.
#:
#: Every tick repaints the whole viewport, because the view is in
#: FullViewportUpdate, affordable for the reason that mode is affordable at
#: all (paint() blits one already-composited image), but only while there is
#: something to animate. **The timer must stop when there is no selection**, or
#: an idle editor with a document open burns a repaint eight times a second
#: forever.
SELECTION_ANT_PERIOD_MS = 125

SELECTION_ANT_STEP = 1

#: How long the compositor's split cache stays resident after the last
#: composite that used it. A blend combo or wheel change has no end event, so
#: without this the cache (up to about 1 GiB) would outlive its gesture.
SPLIT_CACHE_IDLE_MS = 2000

#: Half the sprite-offset crosshair's arm length, in **device** pixels.
#:
#: Device rather than scene, drawn with a cosmetic pen, for the reason the
#: ants' dashes are: a crosshair measured in image pixels is a speck at 1/32
#: and fills the viewport at 64x. It matches `tools/offsets.py`'s grab radius
#: on purpose: a handle whose hit area is larger or smaller than the mark
#: drawn for it reads as a misaligned tool.
OFFSET_CROSSHAIR_REACH = 8.0

#: The crosshair's overlay margin, in scene units, same arithmetic as the clone
#: ring's: arm reach plus half the backing pen plus a hairline, times the scene
#: units a device pixel is worth at 1/32. `SELECTION_OVERLAY_MARGIN` alone is
#: one device pixel of that, far short of the arms.
OFFSET_CROSSHAIR_MARGIN = (OFFSET_CROSSHAIR_REACH + 1.5 + 1.0) * SELECTION_OVERLAY_MARGIN

#: The smallest Sprite Check mark, in **device** pixels across: one image pixel
#: outside its finding, but never a speck at a coarse zoom.
CHECK_MARK_MIN_PX = 9.0

#: The selected finding's mark is drawn with a wider pen pair than the rest.
CHECK_MARK_CURRENT_PEN_PX = 4

#: The marks' overlay margin past their findings, in scene units: the image
#: pixel they sit outside, then half the smallest mark plus half the widest pen
#: plus a hairline, times the scene units a device pixel is worth at 1/32.
CHECK_MARK_MARGIN = 1.0 + (
    CHECK_MARK_MIN_PX / 2.0 + CHECK_MARK_CURRENT_PEN_PX / 2.0 + 1.0
) * SELECTION_OVERLAY_MARGIN

#: Radius of the clone-source ring, in **device** pixels, for the crosshair's
#: reason. A ring rather than a cross so it cannot be read as the sprite origin.
CLONE_SOURCE_RADIUS = 6.0

#: The ring's overlay margin, in scene units: radius plus half the backing pen
#: plus a hairline, times the scene units a device pixel is worth at 1/32.
CLONE_SOURCE_MARGIN = (CLONE_SOURCE_RADIUS + 1.5 + 1.0) * SELECTION_OVERLAY_MARGIN

#: A handle's overlay margin, in scene units, same arithmetic as the clone
#: ring's: half the square plus half the backing pen plus a hairline, times
#: the scene units a device pixel is worth at the ladder's coarsest step.
#: Handles are not clamped to the image, so each point grows the bounding
#: rect by this rather than relying on a constant sized for the document.
HANDLES_MARGIN = (TRANSFORM_HANDLE_PX / 2.0 + 1.5 + 1.0) * SELECTION_OVERLAY_MARGIN

#: The wash over selected typed text: translucent, so the glyphs read through.
TEXT_SELECTION_COLOUR = QColor(0x33, 0x99, 0xFF, 0x60)

#: Side of a mirror line's knob, the triangle at each end of a shown line that
#: drags it, in **device** pixels for the crosshair's reason. Odd, so the tip
#: lands on the line rather than half a pixel beside it.
MIRROR_KNOB_PX = 9

#: How far outside the image edge a knob's inner edge sits, in device pixels.
#: **Clear of a whole-image Move frame**: its edge handles take a press up to
#: `HANDLE_RADIUS_PX` (6) out and its rotation grip up to `ROTATION_STALK_PX`
#: plus that (22) out above the top edge's centre, exactly where a centred
#: knob sits. A press on the line itself is where symmetric sprites get
#: painted, so the line cannot be the grab target, and just outside the edge
#: is taken.
MIRROR_KNOB_GAP_PX = 24

#: The width of a knob's dark backing pen, in device pixels: the light fill
#: is drawn over it, so half of it shows as a rim.
MIRROR_KNOB_PEN_PX = 3

#: The knobs' overlay margin, in scene units, by the crosshair's arithmetic:
#: gap plus side plus half the backing pen plus a hairline, times the scene
#: units a device pixel is worth at the ladder's coarsest step.
MIRROR_KNOB_MARGIN = (
    MIRROR_KNOB_GAP_PX + MIRROR_KNOB_PX + MIRROR_KNOB_PEN_PX / 2.0 + 1.0
) * SELECTION_OVERLAY_MARGIN

#: A knob's axis to the pointer shown over it: the vertical line's knobs drag
#: sideways, the horizontal line's up and down.
MIRROR_KNOB_CURSORS = {"x": Qt.SizeHorCursor, "y": Qt.SizeVerCursor}

#: Arrow key to the whole-pixel step it nudges a live tool's content by.
#:
#: One image pixel per press regardless of zoom, which is the point of having
#: it at all: positioning by drag is limited to what a screen pixel is worth,
#: and at 25% that is four image pixels. Ctrl+Arrow multiplies this by
#: `ARROW_FAST_MULTIPLIER`, for covering distance without switching to a drag:
#: a fixed image-pixel count rather than a zoom-dependent screen-pixel one,
#: so the fast nudge means the same thing at every zoom too.
_ARROW_STEPS = {
    Qt.Key_Left: (-1, 0),
    Qt.Key_Right: (1, 0),
    Qt.Key_Up: (0, -1),
    Qt.Key_Down: (0, 1),
}

ARROW_FAST_MULTIPLIER = 10


def checker_pixmap() -> QPixmap:
    """The 2x2-cell tile the checkerboard brush repeats, for the active theme.

    Built lazily and cached, because a QPixmap cannot be constructed before a
    QApplication exists and this module is imported before one does. **Keyed
    by the two colours rather than by theme name**: re-importing a theme under
    its own name with new checkers would otherwise show the old tile with no
    error, and a cache keyed by value cannot go stale. There are only ever
    about as many entries as themes. Signature stays argument-free, so every
    existing call site is unchanged.

    **Public because the canvas is no longer the only thing that draws it.**
    The status bar's colour swatch composites its sample over this same tile,
    and it has to be the same one: two checkerboards drawn from separately
    chosen colours would disagree about what "transparent" looks like in a
    program whose whole subject is transparency.
    """
    cache = getattr(checker_pixmap, "_cache", None)
    if cache is None:
        cache = {}
        checker_pixmap._cache = cache

    canvas = themes.active().canvas
    key = (canvas.checker_light.rgba(), canvas.checker_dark.rgba())
    cached = cache.get(key)
    if cached is not None:
        return cached

    pixmap = QPixmap(CHECKER_SIZE * 2, CHECKER_SIZE * 2)
    pixmap.fill(canvas.checker_light)
    painter = QPainter(pixmap)
    painter.fillRect(0, 0, CHECKER_SIZE, CHECKER_SIZE, canvas.checker_dark)
    painter.fillRect(
        CHECKER_SIZE, CHECKER_SIZE, CHECKER_SIZE, CHECKER_SIZE, canvas.checker_dark
    )
    painter.end()
    cache[key] = pixmap
    return pixmap


# ----------------------------------------------------------------------
# Input bindings: the single lookup seam
# ----------------------------------------------------------------------

SCROLL_VERTICAL = "scroll-vertical"
SCROLL_HORIZONTAL = "scroll-horizontal"
ZOOM = "zoom"
#: One step of the active tool's size per notch, through the handler the
#: window installs with `set_tool_size_handler`.
TOOL_SIZE = "tool-size"

#: What a wheel event does by default, by modifier. The browser/document-editor
#: convention, not Paint.NET's: plain wheel scrolls, Ctrl+wheel zooms,
#: Shift+wheel scrolls across. Alt+wheel resizes the tool, as in many paint
#: programs.
#:
#: Only the default: each `CanvasWidget` holds its own bindings, pushed in by
#: the window through `set_wheel_bindings`, so rebinding one canvas never
#: reaches another. The preference itself is stored per slot by name
#: (`WHEEL_SLOTS`); translating a slot to Qt modifiers happens here.
#: Keyed by the modifiers' integer value, not by the enum member: an event
#: carries a Qt.KeyboardModifiers flag combination, and looking that up against
#: enum-member keys relies on their hashes coinciding.
DEFAULT_WHEEL_BINDINGS = {
    int(Qt.NoModifier): SCROLL_VERTICAL,
    int(Qt.ControlModifier): ZOOM,
    int(Qt.ShiftModifier): SCROLL_HORIZONTAL,
    int(Qt.AltModifier): TOOL_SIZE,
}

#: The modifier slots a wheel binding can be set for, by their stored names.
WHEEL_SLOTS = ("plain", "ctrl", "shift", "alt")

_SLOT_MODIFIERS = {
    "plain": int(Qt.NoModifier),
    "ctrl": int(Qt.ControlModifier),
    "shift": int(Qt.ShiftModifier),
    "alt": int(Qt.AltModifier),
}


def bindings_from_slots(slots) -> dict:
    """The modifier-keyed lookup `wheel_action` reads, from a slot-keyed dict.

    Every slot in `WHEEL_SLOTS` must be present: the window pushes a fully
    resolved set, so a missing one is a caller bug and raises `KeyError`.
    """
    return {_SLOT_MODIFIERS[slot]: slots[slot] for slot in WHEEL_SLOTS}


def wheel_action(modifiers, bindings=None) -> str:
    """The action a wheel event with these modifiers performs.

    `bindings` is a `bindings_from_slots` lookup, `DEFAULT_WHEEL_BINDINGS` when
    omitted. Unknown combinations fall back to plain scrolling whatever the
    slots hold, rather than to zoom: an accidental zoom is disorienting and
    takes deliberate work to undo, whereas an accidental scroll is
    self-evident and reverses itself.
    """
    if bindings is None:
        bindings = DEFAULT_WHEEL_BINDINGS
    return bindings.get(int(modifiers), SCROLL_VERTICAL)


#: Qt's modifier flags to the tool protocol's own, one pair at a time.
_MODIFIER_FLAGS = (
    (Qt.ShiftModifier, MOD_SHIFT),
    (Qt.ControlModifier, MOD_CTRL),
    (Qt.AltModifier, MOD_ALT),
)

#: The keys the Constrain binding can name, by their stored names.
CONSTRAIN_SLOTS = ("shift", "ctrl", "alt")

#: Each modifier key, as the Qt flag its own press and release change.
_MODIFIER_KEYS = {
    Qt.Key_Shift: Qt.ShiftModifier,
    Qt.Key_Control: Qt.ControlModifier,
    Qt.Key_Alt: Qt.AltModifier,
}


def tool_modifiers(modifiers, constrain) -> int:
    """Qt's modifier state as the flags `daubed.tools` declares.

    **The one place the two vocabularies meet.** `daubed/tools/base.py` gives
    its flags their own values rather than copying Qt's, so that a Qt-free
    package cannot silently depend on Qt's numbering, which makes a
    translation necessary, and makes it worth having exactly once.

    `constrain` is the Qt flag of the bound Constrain key: held, it adds
    `MOD_CONSTRAIN` beside that key's own flag. No default, so a caller that
    forgot the binding fails loudly instead of quietly staying on Shift.
    """
    translated = 0
    for qt_flag, tool_flag in _MODIFIER_FLAGS:
        if modifiers & qt_flag:
            translated |= tool_flag
    if modifiers & constrain:
        translated |= MOD_CONSTRAIN
    return translated


def _premultiplied_argb(colour: QColor) -> np.uint32:
    """`colour` as one packed uint32 in `Format_ARGB32_Premultiplied`.

    Premultiplied explicitly rather than by handing Qt a straight-alpha value:
    the display buffer's format is premultiplied, and skipping the multiply
    makes the wash visibly too bright rather than raising anything.
    """
    alpha = colour.alpha()
    red = colour.red() * alpha // 255
    green = colour.green() * alpha // 255
    blue = colour.blue() * alpha // 255
    return np.uint32((alpha << 24) | (red << 16) | (green << 8) | blue)


def _premultiplied_ramp(colour: QColor) -> np.ndarray:
    """256 packed premultiplied values, entry `c` being `colour` at `c/255` of
    its own strength: a feathered wash is one gather through this.

    Each premultiplied channel is scaled, so every entry stays a valid
    premultiplied pixel, entry 255 is `_premultiplied_argb(colour)` exactly and
    entry 0 is fully clear.
    """
    base = int(_premultiplied_argb(colour))
    channels = np.array(
        [(base >> shift) & 0xFF for shift in (24, 16, 8, 0)], dtype=np.uint32
    )
    level = np.arange(256, dtype=np.uint32)[:, None]
    scaled = (channels[None, :] * level + 127) // 255
    return (
        (scaled[:, 0] << 24) | (scaled[:, 1] << 16) | (scaled[:, 2] << 8) | scaled[:, 3]
    ).astype(np.uint32)


class _BandRaster:
    """One selection band's traced outline and the reduced raster it came
    from, cached together so the wash and the ants read the same array.

    Everything is in the selection's own frame (see `render/ants.trace_local`),
    so the entry describes a shape rather than a place: it is keyed on the
    mask arrays, the bounds' size, the bounds-relative window and the step, and
    a translated selection sharing those arrays is the same entry.

    Reduced arrays rather than ARGB, so changing the shade colour never
    invalidates anything. `levels` is the feather's max-reduced coverage over
    `trace.region`, filled on the first washed paint: a band drawn with no wash
    (a floating piece) never pays for it.
    """

    __slots__ = ("packed", "coverage", "size", "window", "step", "trace", "levels")

    def __init__(self, selection, window: Rect, step: int, trace) -> None:
        self.packed = selection.packed
        self.coverage = selection.coverage
        self.size = (selection.bounds.w, selection.bounds.h)
        self.window = window
        self.step = step
        self.trace = trace
        self.levels: np.ndarray | None = None

    def fits(self, selection, window: Rect, step: int) -> bool:
        """Whether this entry was traced from `selection`'s own arrays over
        the same bounds-relative window at the same step."""
        return (
            self.packed is selection.packed
            and self.coverage is selection.coverage
            and self.size == (selection.bounds.w, selection.bounds.h)
            and self.window == window
            and self.step == step
        )

    def shared_with(self, selection) -> _BandRaster:
        """An entry for `selection`, whose mask equals this one's, reusing
        this trace. The feather's levels come along only for the very same
        coverage array: equal masks say nothing about equal coverage."""
        twin = _BandRaster(selection, self.window, self.step, self.trace)
        if self.coverage is selection.coverage:
            twin.levels = self.levels
        return twin


# ----------------------------------------------------------------------
# The brush footprint outline
# ----------------------------------------------------------------------

#: Below this on-screen width, in device pixels, the footprint outline is not
#: drawn: the crosshair pointer already covers a dab that small.
FOOTPRINT_MIN_DEVICE_PX = 6

#: Width of the dark under-pen, in device pixels. The light pen on top is 1.
FOOTPRINT_DARK_PEN_PX = 3

#: Most copy outlines a hover shows, the ones nearest the pointer. Measured
#: 2026-10-25: 209 outlines on a 1024x1024 image tiled at interval 70 took a
#: hover move from 0.8 ms to 4.5 ms, past the frame budget at slow hardware;
#: capped at 64 it takes 2.2 ms.
MAX_FOOTPRINT_GHOSTS = 64


def _spatial_parts(preview) -> tuple[WindowPreview, ...]:
    """The spatial (non-pointwise) `WindowPreview`s a stepped build must
    render at full size: `preview` itself, every part of a `LayersPreview` of
    them, or none."""
    if isinstance(preview, LayersPreview):
        parts = preview.parts
    else:
        parts = (preview,)
    if all(isinstance(part, WindowPreview) and not part.pointwise for part in parts):
        return parts
    return ()


def _cropping(part: WindowPreview, rendered: np.ndarray) -> WindowPreview:
    """`part` answering from its cached full-size `rendered` pixels."""
    return dataclasses.replace(part, render=lambda window: rendered[window.slices()])


def footprint_path(mask: np.ndarray) -> QPainterPath:
    """The boundary of a boolean mask as axis-aligned segments, in pixel units.

    Traces cell edges where a True cell meets a False one (or the mask edge),
    merging collinear runs into single segments, so a stair-stepped disc comes
    out as exactly the pixels a dab covers rather than a smoothed circle.
    Origin is the mask's top-left corner.
    """
    mask = np.asarray(mask, dtype=bool)
    padded = np.pad(mask, 1)
    path = QPainterPath()
    # Horizontal edges: row boundary b sits between padded rows b and b+1.
    horizontal = padded[:-1, 1:-1] != padded[1:, 1:-1]
    for y, row in enumerate(horizontal):
        _add_runs(path, row, lambda a, b, y=y: ((a, y), (b, y)))
    vertical = padded[1:-1, :-1] != padded[1:-1, 1:]
    for x, column in enumerate(vertical.T):
        _add_runs(path, column, lambda a, b, x=x: ((x, a), (x, b)))
    return path


def _add_runs(path: QPainterPath, flags: np.ndarray, ends) -> None:
    """Add one segment per run of True in `flags`, mapped to points by `ends`."""
    start = None
    for i, flag in enumerate(list(flags) + [False]):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            (ax, ay), (bx, by) = ends(start, i)
            path.moveTo(float(ax), float(ay))
            path.lineTo(float(bx), float(by))
            start = None


class FootprintItem(QGraphicsItem):
    """The outline of what one dab would cover, positioned at the hovered pixel.

    Its own item rather than another overlay on `CanvasItem`, so that moving it
    per hover touches neither that item's bounding rect nor its overlay logic.
    The path is built once per mask and reused, since a hover asks for the same
    size on every move.

    Under mirror painting the canvas places one more of these at each mirror
    twin, each its own item for the same reason: one item holding every copy
    would span the image, and every hover move would repaint all of it.
    """

    def __init__(self) -> None:
        super().__init__()
        self._key = None
        self._path = QPainterPath()
        self._extent = QRectF()
        self._margin = 0.0
        self.setZValue(1.0)
        self.setAcceptedMouseButtons(Qt.NoButton)
        self.setVisible(False)

    @property
    def path(self) -> QPainterPath:
        return self._path

    def set_mask(self, mask: np.ndarray) -> None:
        key = (mask.shape, mask.tobytes())
        if key == self._key:
            return
        self.prepareGeometryChange()
        self._key = key
        self._path = footprint_path(mask)
        self._extent = QRectF(0.0, 0.0, float(mask.shape[1]), float(mask.shape[0]))

    def set_scale(self, scale: float) -> None:
        """Size the bounding margin for the cosmetic pens at this zoom."""
        margin = (FOOTPRINT_DARK_PEN_PX / 2.0 + 1.0) / max(scale, 1e-6)
        if margin != self._margin:
            self.prepareGeometryChange()
            self._margin = margin

    def boundingRect(self) -> QRectF:
        m = self._margin
        return self._extent.adjusted(-m, -m, m, m)

    def paint(self, painter: QPainter, option, widget=None) -> None:
        painter.save()
        painter.setRenderHint(QPainter.Antialiasing, False)
        painter.setBrush(Qt.NoBrush)
        for colour, width in (
            (SELECTION_ANT_DARK, FOOTPRINT_DARK_PEN_PX),
            (SELECTION_ANT_LIGHT, 1),
        ):
            pen = QPen(colour, width)
            pen.setCosmetic(True)
            # Square caps close the corners where two separate segments meet.
            pen.setCapStyle(Qt.SquareCap)
            painter.setPen(pen)
            painter.drawPath(self._path)
        painter.restore()


# ----------------------------------------------------------------------
# The scene item
# ----------------------------------------------------------------------


@dataclasses.dataclass(frozen=True, eq=False)
class CanvasReference:
    """A reference image as the canvas draws it. Qt only reads `image`, and
    `buffer` is the numpy array under it: a QImage built over a memoryview
    keeps no reference, so the canvas must hold the owner itself."""

    image: QImage
    placement: ReferencePlacement
    opacity: float
    size_mode: ReferenceSize = ReferenceSize.FIT
    offset: tuple[float, float] = (0.0, 0.0)
    buffer: object = None

    def __eq__(self, other) -> bool:
        return (
            isinstance(other, CanvasReference)
            and self.image.cacheKey() == other.image.cacheKey()
            and (self.placement, self.opacity, self.size_mode, self.offset)
            == (other.placement, other.opacity, other.size_mode, other.offset)
        )

    __hash__ = None


class CanvasItem(QGraphicsItem):
    """Paints one document. Scene coordinates are image pixels, 1:1."""

    def __init__(self, compositor: DocumentCompositor | None = None) -> None:
        super().__init__()
        # Without this flag Qt5 hands `paint()` an `exposedRect` equal to the
        # whole `boundingRect()`, so every "clipped to what is on screen" path
        # below is a no-op that looks like an optimisation. Verified: at
        # 5000x5000 the flag takes `exposedRect` from the full document rect to
        # the ~384x284 actually on screen.
        self.setFlag(QGraphicsItem.ItemUsesExtendedStyleOption, True)
        self._compositor = compositor
        #: Off by default, on the user's instruction after testing: the grid
        #: is a working aid at high zoom, not a thing every new document
        #: should open showing. `PIXEL_GRID_MIN_SCALE` already keeps it off
        #: below 400% regardless; this is the separate on/off switch the View
        #: menu and toolbar drive, and it now starts in the off position too.
        self._grid_enabled = False
        #: Display only: whether the tile copies show. The ring itself follows
        #: the tiling mode in `_symmetry` (`ring_axes`), so this switch alone
        #: draws nothing; it only hides the copies a mode would show. Nothing
        #: about the document changes either way, so this never recomposites.
        self._tiling_enabled = True
        #: Display only: whether the interval lattice lines draw (off under No
        #: Overpainting, which paints no repeats). Never moves the bounding rect.
        self._lattice_enabled = True
        #: Axes an effect dialog adds to the ring while it is open, or None.
        #: Display only: tools paint by `_symmetry`, which this never touches.
        self._ring_override: tuple[bool, bool] | None = None
        #: Display only, like tiling: one layer on its own instead of the
        #: composite, see `render/frame_view.py`. Never recorded, never
        #: touches `visible`, so an animated save is unaffected by it.
        self._frame_view_enabled = False
        self._onion = OnionSkin()
        #: A layer index shown instead of the active one while playback runs,
        #: or None. Set means playing: see `_frame_view_layers`.
        self._displayed_layer: int | None = None
        self._frame_cache = FrameViewCache()
        #: A reference image drawn under or over the document, or None.
        #: Display only: no layer, no history, never saved.
        self._reference: CanvasReference | None = None
        #: Display only, like tiling: an index-to-index table (a COLORMAP
        #: row, a palette cycle phase) the indexed composite is drawn
        #: through, or None. See `set_display_remap`.
        self._display_remap: np.ndarray | None = None
        #: The composite's indices regathered through the remap, over the
        #: rect in `_display_key`: `(remap bytes, compositor serial,
        #: palette, rect)`. See `_display_composite`.
        self._display_buffer: ArgbBuffer | None = None
        self._display_key = None
        #: `(remap bytes, palette, display palette)` for Frame View.
        self._display_palettes = None
        #: One of `daubed.ui.settings.ZOOM_INTERPOLATION_MODES`. "auto" is
        #: this item's own default, matching a `settings=None` window: see
        #: `_wants_smooth`.
        self._zoom_interpolation = "auto"
        #: The view's pixel aspect, pushed in by `CanvasWidget.set_pixel_aspect`.
        #: Square takes the plain blit at every scale; see `_blit`.
        self._pixel_aspect = PIXEL_ASPECT_SQUARE
        #: The composite's sharp-rows enlargements from the last paint, keyed
        #: on `(stamp, crop, across, down)`. See `_blit_sharp_rows`.
        self._sharp_rows_cache: dict = {}
        self._selection = None
        self._selection_preview = None
        self._hide_existing_selection = False
        self._floating = None
        self._floating_buffer: ArgbBuffer | None = None
        self._floating_source = None
        self._offset_marker = None
        self._offset_preview = None
        #: Sprite Check findings as an `(n, 4)` float array of `x0, y0, x1,
        #: y1`, the selected one apart, and their union for `boundingRect`.
        self._check_marks: np.ndarray | None = None
        self._check_mark_current: tuple[float, float, float, float] | None = None
        self._check_marks_bounds: QRectF | None = None
        self._preview = None
        self._preview_buffer: ArgbBuffer | None = None
        #: The `(rect, step, frame)` the buffer was built over, which can lag
        #: the current one while a rebuild is in flight. `frame` is the uid
        #: of the one layer Frame View showed, or None for the whole stack.
        self._preview_buffer_window: tuple[Rect, int, int | None] | None = None
        self._preview_key = None
        #: A built buffer no paint has blitted yet: the perf trace's `shown`.
        self._preview_unshown = False
        #: `(spec, {layer uid: full-resolution render})` for a stepped spatial
        #: `WindowPreview` or `LayersPreview`.
        self._preview_full = None
        #: The background build. See `ui/preview_worker.py`.
        self._preview_executor = None
        #: Bumped on every request and every spec change, so a result that
        #: comes back for anything but the latest request is dropped unseen.
        self._preview_generation = 0
        self._preview_token: CancelToken | None = None
        #: The key the in-flight build is for, or None when nothing is.
        self._preview_inflight_key = None
        #: Set around a synchronous build, so its delivery skips `update()`.
        self._preview_delivering_inline = False
        #: Installed by `CanvasWidget`: told True/False as a build starts/ends.
        self.preview_rendering_changed = None
        self._clone_source = None
        #: Which mirror axes to draw. Window state pushed in, never read from a tool.
        self._symmetry: Symmetry = NO_SYMMETRY
        self._transform_frame = None
        self._handles = None
        #: The typing caret and selection, a `tools.text_edit.TextCaret`, and
        #: whether the caret line shows right now (focus and blink phase).
        self._text_caret = None
        self._caret_shown = False
        self._pixels_in_hand = False
        self._ant_phase = 0
        #: `_BandRaster` entries, most recently used first. See `_band_raster`.
        self._band_cache: list[_BandRaster] = []
        #: Scratch for the selection wash: the cached reduced raster expanded
        #: through the shade colour, refilled every paint. Kept out of the
        #: band cache so a colour change costs one `np.where` rather than a
        #: miss, and so each cached entry holds bits rather than pixels.
        self._wash_buffer: ArgbBuffer | None = None
        #: Seeded from the active theme, observable only on a
        #: `settings=None` window, since `MainWindow` unconditionally applies
        #: the stored preference over it via `set_shade_colour` otherwise.
        self._shade_colour = QColor(themes.active().canvas.selection_wash)

    def set_compositor(self, compositor: DocumentCompositor | None) -> None:
        self.prepareGeometryChange()
        self._compositor = compositor
        self._displayed_layer = None
        # A view of the document that was open, not a setting of the canvas.
        self._display_remap = None
        self._release_overlay_scratch()
        self.update()

    def _release_overlay_scratch(self) -> None:
        """Drop the band cache and the wash buffer.

        Neither was ever invalidated before, so the item held strong references
        to up to two masks for as long as it lived: a 5000x5000 selection mask
        is 25 MB, and closing the document it belonged to did not free it. The
        wash buffer is the same shape of leak one step larger, since it is
        pixels rather than bits.

        Called on a document swap rather than on every selection change: a new
        selection simply misses the cache, which costs one trace, while
        clearing on each one would throw away the *other* band's entry in a
        pass that is about to paint it.
        """
        self._band_cache = []
        self._wash_buffer = None
        self._frame_cache.clear()
        self._drop_display_buffers()

    def _drop_display_buffers(self) -> None:
        self._display_buffer = None
        self._display_key = None
        self._display_palettes = None
        self._sharp_rows_cache = {}

    @property
    def grid_enabled(self) -> bool:
        return self._grid_enabled

    def set_grid_enabled(self, enabled: bool) -> None:
        if self._grid_enabled != bool(enabled):
            self._grid_enabled = bool(enabled)
            self.update()

    @property
    def lattice_enabled(self) -> bool:
        return self._lattice_enabled

    def set_lattice_enabled(self, enabled: bool) -> None:
        if self._lattice_enabled != bool(enabled):
            self._lattice_enabled = bool(enabled)
            self.update()

    @property
    def tiling_enabled(self) -> bool:
        return self._tiling_enabled

    def set_tiling_enabled(self, enabled: bool) -> None:
        """Show or hide the tile copies the tiling mode lays out.

        **`prepareGeometryChange` before the flag flips**, unlike the grid:
        this one changes what `boundingRect()` returns, and Qt's scene index
        otherwise goes on using a rect the item no longer agrees with, which
        shows as stale pixels in a region that was never repainted.
        """
        if self._tiling_enabled == bool(enabled):
            return
        self.prepareGeometryChange()
        self._tiling_enabled = bool(enabled)
        self.update()

    @property
    def ring_axes(self) -> tuple[bool, bool]:
        """`(horizontal, vertical)`: which ways the ring of copies extends.
        The tiling mode's axes while copies are shown, neither otherwise."""
        return self._ring_axes_for(self._symmetry)

    def _ring_axes_for(self, symmetry: Symmetry) -> tuple[bool, bool]:
        extra = self._ring_override or (False, False)
        if not self._tiling_enabled:
            return extra
        return (symmetry.tile_horizontal or extra[0], symmetry.tile_vertical or extra[1])

    @property
    def ring_override(self) -> tuple[bool, bool] | None:
        return self._ring_override

    def set_ring_override(self, axes: tuple[bool, bool] | None) -> None:
        """Add `axes` to the ring whatever the tiling mode and the show
        switch say, or stop adding any with None. Display only."""
        axes = None if axes is None else (bool(axes[0]), bool(axes[1]))
        if axes == self._ring_override:
            return
        before = self.ring_axes
        previous, self._ring_override = self._ring_override, axes
        grows_or_shrinks = self.ring_axes != before
        self._ring_override = previous
        if grows_or_shrinks:
            # Before the change, `set_tiling_enabled`'s reason: the bounding rect moves.
            self.prepareGeometryChange()
        self._ring_override = axes
        self.update()

    @property
    def ring_shown(self) -> bool:
        return any(self.ring_axes)

    @property
    def symmetry(self) -> Symmetry:
        return self._symmetry

    def set_symmetry(self, symmetry: Symmetry) -> None:
        """Show or hide the mirror painting lines, their knobs and the tiling
        lattice, and reshape the ring of tile copies, which follows the
        tiling mode.

        The lines and the lattice are clipped to the image, but the knobs sit
        outside it, so the bounding rect grows by `MIRROR_KNOB_MARGIN` while
        either mirror toggle is on, and **a toggle flipping announces a
        geometry change first**, tiling's shape. Moving a line moves its
        knobs along the edge, inside that margin, so it only repaints.
        """
        if self._symmetry == symmetry:
            return
        if self._shows_knobs(self._symmetry) != self._shows_knobs(
            symmetry
        ) or self.ring_axes != self._ring_axes_for(symmetry):
            self.prepareGeometryChange()
        self._symmetry = symmetry
        self.update()

    @staticmethod
    def _shows_knobs(symmetry: Symmetry) -> bool:
        """Whether `symmetry` draws a mirror line, and so its knobs. The
        mirror toggles only, never `active`, which the tile flags also set."""
        return symmetry.horizontal or symmetry.vertical

    def _document_size(self) -> Size:
        """The document's own size, which the lines and knobs resolve against:
        `image_size` is the compositor's buffer, which lags a crop until the
        next composite, while the tools read `document.size`."""
        if self._compositor is None:
            return Size(0, 0)
        return self._compositor.document.size

    def _mirror_knobs(self, scale: float) -> list[tuple[str, str, QRectF]]:
        """Each shown line's two knobs as `(axis, end, rect)`, in scene units
        at `scale`: "x" for the vertical line (ends "top" and "bottom"), "y"
        for the horizontal one ("left" and "right").

        **The one source of a knob's geometry**: the paint draws its triangle
        in `rect` and the view hit-tests `rect`, so what is drawn and what
        can be grabbed cannot drift apart. Sized in device pixels and
        converted back, so a knob is the same size on screen at every zoom.
        """
        symmetry = self._symmetry
        size = self._document_size()
        if not self._shows_knobs(symmetry) or size.is_empty:
            return []
        x2, y2 = symmetry.axes.lines(size)
        unit = 1.0 / max(scale, 1e-6)
        side = MIRROR_KNOB_PX * unit
        gap = MIRROR_KNOB_GAP_PX * unit
        knobs = []
        if symmetry.horizontal:
            left = x2 / 2.0 - side / 2.0
            knobs.append(("x", "top", QRectF(left, -gap - side, side, side)))
            knobs.append(("x", "bottom", QRectF(left, size.h + gap, side, side)))
        if symmetry.vertical:
            top = y2 / 2.0 - side / 2.0
            knobs.append(("y", "left", QRectF(-gap - side, top, side, side)))
            knobs.append(("y", "right", QRectF(size.w + gap, top, side, side)))
        return knobs

    @property
    def display_remap(self) -> np.ndarray | None:
        return self._display_remap

    def set_display_remap(self, remap) -> None:
        """Draw the indexed composite through `remap` (`uint8[256]`, see
        `core/palette_view.py`), or normally with None.

        The grid's shape: `update()` only, never `invalidate()`. A remap is a
        view, not an edit, so it bumps no revision, records nothing and
        leaves the compositor's buffer, fingerprint and dirty rect alone. A
        truecolour document draws unchanged, since it has no indices.
        """
        table = None if remap is None else as_remap(remap)
        current = self._display_remap
        if table is None and current is None:
            return
        if table is not None and current is not None and np.array_equal(table, current):
            return
        self._display_remap = table
        if table is None:
            self._drop_display_buffers()
        self.update()

    def _display_composite(self, rect: Rect) -> tuple[QImage, Rect, tuple]:
        """The composite as drawn, as `(image, covered, stamp)`: `image`
        stands for the document rect `covered`, which contains `rect`, and
        equal stamps mean equal pixels (what `_blit` keys a kept enlargement
        on), taken from the same branch that chose the image.

        With no remap, or with no indices to remap, this is `composite()`
        over the whole document, untouched. Otherwise the composite's
        indices over `rect` are gathered through `display_lut`, which is why
        `composite()` runs first even then: it brings `indices` up to date.

        **Keyed on the compositor's `serial`, not its fingerprint.** A plain
        `invalidate(rect)` recomposites without moving the fingerprint, and a
        buffer keyed on the fingerprint would go on showing the old pixels
        there. The remap bytes and the palette (by identity: every edit
        returns a new one) are in the key too, so a new light row or cycle
        phase regathers. Reused whenever the cached rect contains the one
        asked for. Windowed rather than whole-document because a stroke
        writes on every mouse move: a full regather measured 25 ms at
        4096x4096, and the exposed window at or above 1:1 is bounded by the
        viewport.
        """
        compositor = self._compositor
        image = compositor.composite()
        remap = self._display_remap
        indices = compositor.indices
        palette = compositor.document.palette
        if remap is None or indices is None or palette is None:
            size = compositor.size
            return image, Rect(0, 0, size.w, size.h), ("composite", compositor.serial)
        remap_bytes = remap.tobytes()
        serial = compositor.serial
        key = self._display_key
        if (
            key is None
            or key[0] != remap_bytes
            or key[1] != serial
            or key[2] is not palette
            or key[3].intersect(rect) != rect
        ):
            buffer = self._display_buffer
            if buffer is None or buffer.size != rect.size:
                buffer = ArgbBuffer(rect.size)
            np.take(display_lut(palette, remap), indices[rect.slices()], out=buffer.array)
            self._display_buffer = buffer
            self._display_key = (remap_bytes, serial, palette, rect)
        assert self._display_buffer is not None
        return self._display_buffer.image, self._display_key[3], ("remap", self._display_key)

    def _display_palette(self, palette):
        """`palette` as Frame View should expand it: through the remap when
        one is set. Cached, so the frame cache's palette hash stays put
        between paints."""
        remap = self._display_remap
        if remap is None or palette is None:
            return palette
        remap_bytes = remap.tobytes()
        cached = self._display_palettes
        if cached is None or cached[0] != remap_bytes or cached[1] is not palette:
            cached = (remap_bytes, palette, display_palette(palette, remap))
            self._display_palettes = cached
        return cached[2]

    @property
    def frame_view_enabled(self) -> bool:
        return self._frame_view_enabled

    def set_frame_view_enabled(self, enabled: bool) -> None:
        # The grid's shape, not tiling's: the bounds do not change.
        if self._frame_view_enabled != bool(enabled):
            self._frame_view_enabled = bool(enabled)
            if not enabled:
                # No paint prunes it while off, and playback may have filled it.
                self._frame_cache.clear()
            self.update()

    @property
    def onion_skin(self) -> OnionSkin:
        return self._onion

    def set_onion_skin(self, onion: OnionSkin) -> None:
        if self._onion != onion:
            self._onion = onion
            self.update()

    @property
    def reference(self) -> CanvasReference | None:
        return self._reference

    def set_reference(self, reference: CanvasReference | None) -> None:
        if self._reference != reference:
            self._reference = reference
            self.update()

    def _paint_reference(
        self, painter: QPainter, placement: ReferencePlacement,
        image_rect: QRectF, exposed: QRectF, smooth: bool,
    ) -> None:
        """Draw the reference clipped to the document's centre copy, when it is
        on and placed at `placement`. Its rect is worked out here from the
        document's current size, so Fit follows a resize."""
        ref = self._reference
        if ref is None or ref.placement is not placement or ref.opacity <= 0.0:
            return
        clip = exposed.intersected(image_rect)
        if clip.isEmpty():
            return
        size = self.image_size
        x, y, w, h = fitted_rect(
            (ref.image.width(), ref.image.height()), (size.w, size.h),
            ref.size_mode, ref.offset,
        )
        painter.save()
        try:
            painter.setClipRect(clip)
            painter.setOpacity(ref.opacity)
            painter.setRenderHint(QPainter.SmoothPixmapTransform, smooth)
            painter.drawImage(
                QRectF(x, y, w, h), ref.image,
                QRectF(0.0, 0.0, float(ref.image.width()), float(ref.image.height())),
            )
        finally:
            painter.restore()

    @property
    def displayed_layer(self) -> int | None:
        return self._displayed_layer

    def set_displayed_layer(self, index: int | None) -> None:
        if self._displayed_layer != index:
            self._displayed_layer = index
            self.update()

    def acknowledge_frame_change(self, rect: Rect | None, layer) -> None:
        """Forward a tool's `accounts_for` to the frame cache, or with no
        layer named, drop every acknowledgement it holds."""
        if layer is None:
            self._frame_cache.forget_acknowledgements()
        else:
            self._frame_cache.acknowledge(rect, layer)

    def _frame_view_layers(self) -> list[tuple[QImage, float]] | None:
        """Frame View's images bottom to top, each with its opacity, or None
        when the composite is what should show.

        **An operation preview does not change this list.** The paint path
        draws the preview in place of the last entry, the shown frame, built
        for that one layer (`_preview_frame`); the ghosts under it stay as
        the frame cache has them, unpreviewed, so a palette adjustment on an
        indexed image leaves them in the old colours until it is applied.

        **While playback shows a frame, the cache keeps every frame it has
        room for** and the onion skin is off. Pruning to the one shown would
        re-expand each frame on every tick (about 220 ms for a 5000x5000
        truecolour frame), so the cost is memory instead, up to the cache's
        byte budget, released by the first paint after playback stops.

        **Fetched nearest first, drawn farthest first.** An insert past the
        budget evicts only frames farther from the shown one than itself, so
        fetching the shown frame and the nearest ghosts first is what keeps
        them, and a ghost that still does not fit is left out rather than
        expanded. The images are pinned until `paint()` calls `release()`.
        """
        if not self._frame_view_enabled:
            return None
        document = self._compositor.document
        if not document.layers:
            return None
        active = self._displayed_layer
        playing = active is not None and 0 <= active < len(document.layers)
        if not playing:
            active = document.active_index
        # Through the display remap, like the composite: a lit or cycled
        # canvas must not show its frames in document colours. The frame
        # cache keys on the palette's hash, so a remap change re-expands.
        palette = self._display_palette(document.palette)
        palette_hash = None if palette is None else hash(palette)
        cache = self._frame_cache
        layers = document.layers
        ghosts = []
        if playing:
            distances = playback_distances(document, active)
        else:
            distances = {active: 0}
            onion = self._onion
            if onion.enabled:
                past, future = onion_neighbours(
                    document, active, onion.before, onion.after, onion.wrap
                )
                ghosts = [
                    (k, past_index, onion.before, PAST_TINT)
                    for k, past_index in enumerate(past, start=1)
                ] + [
                    (k, future_index, onion.after, FUTURE_TINT)
                    for k, future_index in enumerate(future, start=1)
                ]
                distances.update((index, k) for k, index, _, _ in ghosts)
        cache.focus({layers[index].uid: k for index, k in distances.items()})
        frame = cache.image(layers[active], palette, palette_hash)
        # Nearest first (the past side on a tie, as the sort is stable).
        ghosts.sort(key=lambda ghost: ghost[0])
        fetched = []
        for k, index, count, tint in ghosts:
            colour = tint if self._onion.tint else None
            image = cache.ghost(layers[index], palette, colour, palette_hash)
            if image is not None:
                fetched.append((k, image, falloff(self._onion.opacity, k, count)))
        # Farthest first, so a nearer ghost lands over a farther one.
        fetched.sort(key=lambda ghost: -ghost[0])
        shown = [(image, opacity) for _, image, opacity in fetched]
        shown.append((frame, 1.0))
        cache.prune({layers[index].uid for index in distances})
        return shown

    def _preview_frame(self) -> int | None:
        """The uid of the layer Frame View shows, which is what an operation
        preview is built for while it is on, or None with it off (preview the
        whole stack). The layer playback is showing if it is playing, else the
        active one, the same choice `_frame_view_layers` makes."""
        if not self._frame_view_enabled or self._compositor is None:
            return None
        document = self._compositor.document
        layers = document.layers
        if not layers:
            return None
        shown = self._displayed_layer
        if shown is None or not 0 <= shown < len(layers):
            shown = document.active_index
        return layers[shown].uid

    def _tiled_rect(self, size: Size) -> QRectF:
        """The scene-space extent this item covers: the ring while one shows,
        the image rect otherwise."""
        if not self.ring_shown:
            return QRectF(0.0, 0.0, float(size.w), float(size.h))
        extent = tiled_extent(size, axes=self.ring_axes)
        return QRectF(
            float(extent.x), float(extent.y), float(extent.w), float(extent.h)
        )

    @property
    def zoom_interpolation(self) -> str:
        return self._zoom_interpolation

    def set_zoom_interpolation(self, mode: str) -> None:
        if self._zoom_interpolation != mode:
            self._zoom_interpolation = mode
            self.update()

    @property
    def pixel_aspect(self) -> Fraction:
        """Height over width of a shown pixel; under 1 is wide."""
        return self._pixel_aspect

    def set_pixel_aspect(self, aspect: Fraction) -> None:
        """Take the view's pixel aspect, height over width; under 1 is wide."""
        if self._pixel_aspect != aspect:
            self._pixel_aspect = Fraction(aspect)
            # A kept enlargement can be tens of megabytes; none fits the new aspect.
            self._sharp_rows_cache = {}
            self.update()

    def _wants_smooth(self, scale: float) -> bool:
        """Whether this paint resamples rather than staying nearest-neighbour,
        under the tri-state `zoom_interpolation` setting. See its constant's
        docstring in `daubed.ui.settings` for what each mode means; "auto"
        additionally needs `FRACTIONAL_STEPS` to know which steps above 1:1
        it covers.
        """
        if self._zoom_interpolation == "nearest":
            return False
        if self._zoom_interpolation == "smooth":
            return True
        return scale < 1.0 or scale in FRACTIONAL_STEPS

    # ------------------------------------------------------------------
    # Selection overlay
    #
    # All three setters repaint without touching the compositor. An overlay
    # change alters no pixel of the document, so routing it through
    # `invalidate()` would recomposite a region for a line drawn over the top
    # of it, the seam `set_grid_enabled` established.
    # ------------------------------------------------------------------

    @property
    def selection(self):
        return self._selection

    def set_selection(self, selection) -> None:
        if self._selection == selection:
            return
        self._note_geometry_change(self._selection, selection)
        self._selection = selection
        self.update()

    @property
    def selection_preview(self):
        return self._selection_preview

    def set_selection_preview(self, selection, *, hide_existing: bool = False) -> None:
        if (
            self._selection_preview == selection
            and self._hide_existing_selection == hide_existing
        ):
            return
        if self._hide_existing_selection != hide_existing:
            self.prepareGeometryChange()
        else:
            self._note_geometry_change(self._selection_preview, selection)
        self._selection_preview = selection
        self._hide_existing_selection = hide_existing
        self.update()

    @property
    def shade_colour(self) -> QColor | None:
        return self._shade_colour

    def set_shade_colour(self, colour) -> None:
        """The wash colour, or None to draw the outline alone.

        A hue rather than a finished colour: the committed selection and the
        drag band use it at two different alphas, so the value's own alpha is
        not what reaches the screen.
        """
        new = None if colour is None else QColor(colour)
        if new is not None and not new.isValid():
            # An empty or hand-edited settings value degrades to no shading
            # rather than raising. The settings layer stores the string without
            # validating it, deliberately (it has no business knowing what a
            # colour is), so this is where an unusable one stops.
            new = None
        if self._shade_colour == new:
            return
        self._shade_colour = new
        self.update()

    @property
    def floating_block(self):
        return self._floating

    def set_floating_block(self, block) -> None:
        """Show pixels that are being moved and are in no layer yet.

        The display side of `ToolContext.show_floating_preview`. Like the
        selection setters this repaints without touching the compositor: a
        floating piece is not in the document, so there is nothing to
        recomposite.
        """
        if self._floating is block:
            return
        self.prepareGeometryChange()
        self._floating = block
        self.update()

    @property
    def offset_marker(self):
        return self._offset_marker

    def set_offset_marker(self, point) -> None:
        """Where the document says its sprite origin is, or None to hide it.

        The window pushes this and also decides *whether* to: the crosshair is
        shown only while the offsets tool is selected, because a permanent mark
        on every file carrying a `grAb` chunk is noise on a tool nobody chose.
        """
        if self._offset_marker == point:
            return
        self.prepareGeometryChange()
        self._offset_marker = point
        self.update()

    @property
    def check_marks(self) -> tuple[list[Rect], Rect | None]:
        """`(rects, current)` as last set, in image pixels."""
        marks = [] if self._check_marks is None else [
            Rect.from_bounds(*(int(v) for v in row)) for row in self._check_marks
        ]
        cur = self._check_mark_current
        return marks, None if cur is None else Rect.from_bounds(*(int(v) for v in cur))

    def set_check_marks(self, rects, current=None) -> None:
        """Sprite Check's findings, each `Rect` boxed on the canvas, and the
        selected one (`current`) in the highlight colour; `()` takes them down.

        A view, like the offset crosshair: the window pushes these and hides
        them whenever the dock's list is not on show.
        """
        boxes = np.array(
            [(r.x, r.y, r.x + r.w, r.y + r.h) for r in rects], dtype=np.float64
        ).reshape(-1, 4)
        marks = boxes if len(boxes) else None
        cur = None if current is None else (
            float(current.x), float(current.y),
            float(current.x + current.w), float(current.y + current.h),
        )
        same = (
            cur == self._check_mark_current
            and (marks is None) == (self._check_marks is None)
            and (marks is None or np.array_equal(marks, self._check_marks))
        )
        if same:
            return
        self.prepareGeometryChange()
        self._check_marks = marks
        self._check_mark_current = cur
        every = boxes if cur is None else np.vstack([boxes, np.array([cur])])
        self._check_marks_bounds = None if not len(every) else QRectF(
            every[:, 0].min(), every[:, 1].min(),
            every[:, 2].max() - every[:, 0].min(), every[:, 3].max() - every[:, 1].min(),
        )
        self.update()

    def _check_mark_boxes(
        self, scale: float, exposed: QRectF | None = None
    ) -> tuple[list[QRectF], QRectF | None]:
        """The marks as drawn at `scale`, in scene units: `(boxes, current)`,
        the boxes limited to those reaching `exposed` when it is given."""

        def grow(rows: np.ndarray) -> np.ndarray:
            half = CHECK_MARK_MIN_PX / 2.0 / max(scale, 1e-6)
            cx, cy = (rows[:, 0] + rows[:, 2]) / 2.0, (rows[:, 1] + rows[:, 3]) / 2.0
            hw = np.maximum((rows[:, 2] - rows[:, 0]) / 2.0 + 1.0, half)
            hh = np.maximum((rows[:, 3] - rows[:, 1]) / 2.0 + 1.0, half)
            return np.stack([cx - hw, cy - hh, cx + hw, cy + hh], axis=1)

        boxes: list[QRectF] = []
        if self._check_marks is not None:
            grown = grow(self._check_marks)
            if exposed is not None:
                pad = CHECK_MARK_CURRENT_PEN_PX / max(scale, 1e-6)
                grown = grown[
                    (grown[:, 2] >= exposed.left() - pad)
                    & (grown[:, 0] <= exposed.right() + pad)
                    & (grown[:, 3] >= exposed.top() - pad)
                    & (grown[:, 1] <= exposed.bottom() + pad)
                ]
            boxes = [QRectF(x0, y0, x1 - x0, y1 - y0) for x0, y0, x1, y1 in grown.tolist()]
        current = None
        if self._check_mark_current is not None:
            x0, y0, x1, y1 = grow(np.array([self._check_mark_current]))[0].tolist()
            current = QRectF(x0, y0, x1 - x0, y1 - y0)
        return boxes, current

    @property
    def preview(self):
        return self._preview

    def set_preview(self, preview) -> None:
        """Show a whole-image operation preview, or clear it with None.

        **Compared by identity, not equality**, like the floating block: a
        spec carries a callable and a selection, so `==` is at best ambiguous,
        and a fresh spec per value change is the normal case rather than the
        exception.

        Like the other overlay setters this repaints without touching the
        compositor. A preview is not in the document: nothing was written, no
        layer was touched, and the compositor's buffer stays a truthful
        picture of what is actually there.

        **Clearing cancels and joins the background build before returning.**
        An operation's `apply` writes the layer straight after its dialog
        clears the preview, and a build still running would read those pixels
        mid-write. A new spec only cancels: the old build's result is stale
        either way, and the next paint requests the new one.
        """
        if preview is None:
            self._cancel_and_join_preview()
        if self._preview is preview:
            return
        self._preview = preview
        self._preview_key = None
        self._preview_full = None
        self._preview_generation += 1
        if self._preview_token is not None:
            self._preview_token.cancel()
        self._set_inflight(None)
        if preview is None:
            self._preview_buffer = None
            self._preview_buffer_window = None
        self.update()

    def set_preview_executor(self, executor) -> None:
        """Build previews through `executor` from now on (a test seam)."""
        self._cancel_and_join_preview()
        self._preview_executor = executor

    def _cancel_and_join_preview(self) -> None:
        """Stop the in-flight build and wait until it has returned."""
        self._preview_generation += 1
        if self._preview_token is not None:
            self._preview_token.cancel()
            self._preview_token = None
        if self._preview_executor is not None:
            self._preview_executor.cancel_and_join()
        self._set_inflight(None)

    def _set_inflight(self, key) -> None:
        was = self._preview_inflight_key is not None
        self._preview_inflight_key = key
        now = key is not None
        if was != now and self.preview_rendering_changed is not None:
            self.preview_rendering_changed(now)

    @property
    def offset_preview(self):
        return self._offset_preview

    def set_offset_preview(self, point) -> None:
        """An offset mid-drag, before it is recorded. Cleared with None."""
        if self._offset_preview == point:
            return
        self.prepareGeometryChange()
        self._offset_preview = point
        self.update()

    @property
    def clone_source(self):
        return self._clone_source

    def set_clone_source(self, point) -> None:
        """Where a copying tool is sampling from, or None to hide the ring.

        The display side of `ToolContext.show_clone_source`, and ungated,
        unlike the offset preview: no window-pushed marker has to exist first.
        """
        if self._clone_source == point:
            return
        self.prepareGeometryChange()
        self._clone_source = point
        self.update()

    @property
    def handles(self):
        return self._handles

    def set_handles(self, handles) -> None:
        """A tool's in-progress control points and leash lines, or None to
        take them down.

        The display side of `ToolContext.show_handles`. Points and controls
        are not clamped to the image, so unlike the ring above this has a
        bounding rect to grow (`HANDLES_MARGIN`, one per point and one per
        control, since a leash may end on either).
        """
        if self._handles == handles:
            return
        self.prepareGeometryChange()
        self._handles = handles
        self.update()

    @property
    def text_caret(self):
        return self._text_caret

    def set_text_caret(self, caret) -> None:
        """The typing caret and selection, or None to take them down. The
        display side of `ToolContext.show_text_caret`. Unclamped like the
        handles, since text can sit off the canvas, so the rect grows."""
        if self._text_caret == caret:
            return
        self.prepareGeometryChange()
        self._text_caret = caret
        self.update()

    @property
    def caret_shown(self) -> bool:
        return self._caret_shown

    def set_caret_shown(self, shown: bool) -> None:
        """Whether the caret line is drawn right now: the view turns it off
        without focus and on alternate blink ticks. The selection stays."""
        shown = bool(shown)
        if self._caret_shown == shown:
            return
        self._caret_shown = shown
        if self._text_caret is not None:
            self.update()

    def _caret_rect(self) -> QRectF | None:
        """The caret line and every selection box, in scene coordinates."""
        caret = self._text_caret
        if caret is None:
            return None
        rect = QRectF(float(caret.x), float(caret.top), 0.0, float(caret.height))
        for x, y, w, h in caret.selection:
            rect = rect.united(QRectF(float(x), float(y), float(w), float(h)))
        return rect

    @property
    def transform_frame(self):
        return self._transform_frame

    def set_transform_frame(self, quad) -> None:
        """Show the selection-bounds handle frame, or None to take it down.

        The display side of `ToolContext.show_transform_frame`. Repaints
        without touching the compositor, like the other overlays, but
        **prepares a geometry change unconditionally**, like the floating piece
        and the crosshair rather than like the two selection setters. The frame
        is deliberately not clipped to the document (dragging a region off the
        canvas and back must lose nothing), so its rect can move arbitrarily far
        while it is merely being replaced with another frame, and the constant
        overlay margin cannot cover that. Not calling this when the rect grows
        is what leaves stale ink in the margin, which reads as a rendering
        defect rather than as a missing call.
        """
        if self._transform_frame == quad:
            return
        self.prepareGeometryChange()
        self._transform_frame = quad
        self.update()

    @property
    def _shown_offset(self):
        """The drag wins over the document's own, and neither is a fallback for
        an absent marker: with no marker there is no crosshair to preview."""
        if self._offset_marker is None:
            return None
        return (
            self._offset_preview
            if self._offset_preview is not None
            else self._offset_marker
        )

    def set_ant_phase(self, phase: int) -> None:
        self._ant_phase = int(phase)
        if self._selection is not None:
            self.update()

    def _note_geometry_change(self, before, after) -> None:
        """Tell Qt the bounding rect moved, but only when it actually did.

        `prepareGeometryChange` is cheap and calling it needlessly is harmless;
        *not* calling it when the rect grows is what leaves stale pixels in the
        margin, which reads as a rendering bug rather than as a missing call.
        Gated on the transition between "no overlay" and "some overlay" because
        that is the only thing the *selection* overlays' margin depends on:
        the floating piece and the crosshair have their own setters, which
        prepare unconditionally because their rects move rather than merely
        appearing.
        """
        if (before is None) != (after is None):
            self.prepareGeometryChange()

    @property
    def _has_overlay(self) -> bool:
        return (
            self._shows_committed_selection
            or self._selection_preview is not None
            or self._shown_offset is not None
            or self._clone_source is not None
            or self._transform_frame is not None
            or self._handles is not None
            or self._text_caret is not None
            or self._check_marks_bounds is not None
        )

    @property
    def image_size(self) -> Size:
        return Size(0, 0) if self._compositor is None else self._compositor.size

    def boundingRect(self) -> QRectF:
        """The image and its extent outline, grown by the overlay margin while
        an overlay exists, and by a floating piece's own extent while one is
        being moved.

        The image rect grown by `EXTENT_OUTLINE_MARGIN` otherwise: the document
        cannot paint outside its own extent, but the outline frames it from
        just outside and is always drawn. The overlay margin stays conditional
        because a rect permanently larger again would enlarge every repaint
        region for an overlay that is usually not there.

        A selection outline is drawn on the boundary, so it lands one device
        pixel past the last image pixel. See SELECTION_OVERLAY_MARGIN for what
        was measured about that, in particular that this margin is Qt's
        contract being honoured rather than a visible defect being fixed.

        **A floating piece is unbounded, which the margin cannot cover.**
        Dragging content half off the canvas is an ordinary gesture and it can
        go arbitrarily far, so its rect joins the union rather than relying on
        a constant. Same for the crosshair, whose offset is deliberately not
        clamped to the image, and same for the selection-bounds frame, which is
        deliberately not clipped to the document so a region dragged out and
        back loses nothing.

        **The tile copies grow the starting rect rather than replacing
        the result**, so the overlay and floating margins still apply on top
        of the ring: an outline drawn on the boundary reaches past it there
        exactly as it does untiled.

        **The mirror knobs grow it before the early return**, while either
        mirror toggle is on: nothing is selected most of the time, and a
        margin added after that return would do nothing then.
        """
        size = self.image_size
        rect = self._tiled_rect(size).adjusted(
            -EXTENT_OUTLINE_MARGIN,
            -EXTENT_OUTLINE_MARGIN,
            EXTENT_OUTLINE_MARGIN,
            EXTENT_OUTLINE_MARGIN,
        )
        if self._shows_knobs(self._symmetry):
            rect = rect.adjusted(
                -MIRROR_KNOB_MARGIN, -MIRROR_KNOB_MARGIN, MIRROR_KNOB_MARGIN, MIRROR_KNOB_MARGIN
            )
        if not self._has_overlay and self._floating is None:
            return rect
        grown = rect.adjusted(
            -SELECTION_OVERLAY_MARGIN,
            -SELECTION_OVERLAY_MARGIN,
            SELECTION_OVERLAY_MARGIN,
            SELECTION_OVERLAY_MARGIN,
        )
        if self._floating is not None:
            grown = grown.united(
                self._block_rect(self._floating).adjusted(
                    -SELECTION_OVERLAY_MARGIN,
                    -SELECTION_OVERLAY_MARGIN,
                    SELECTION_OVERLAY_MARGIN,
                    SELECTION_OVERLAY_MARGIN,
                )
            )
        shown = self._shown_offset
        if shown is not None:
            grown = grown.united(
                QRectF(float(shown.x), float(shown.y), 0.0, 0.0).adjusted(
                    -OFFSET_CROSSHAIR_MARGIN,
                    -OFFSET_CROSSHAIR_MARGIN,
                    OFFSET_CROSSHAIR_MARGIN,
                    OFFSET_CROSSHAIR_MARGIN,
                )
            )
        source = self._clone_source
        if source is not None:
            grown = grown.united(
                QRectF(float(source.x), float(source.y), 0.0, 0.0).adjusted(
                    -CLONE_SOURCE_MARGIN,
                    -CLONE_SOURCE_MARGIN,
                    CLONE_SOURCE_MARGIN,
                    CLONE_SOURCE_MARGIN,
                )
            )
        if self._transform_frame is not None:
            grown = grown.united(
                self._frame_rect(self._transform_frame).adjusted(
                    -TRANSFORM_FRAME_MARGIN,
                    -TRANSFORM_FRAME_MARGIN,
                    TRANSFORM_FRAME_MARGIN,
                    TRANSFORM_FRAME_MARGIN,
                )
            )
        if self._handles is not None:
            # Leash endpoints are always among `points` or `controls` (see
            # `Handles`), so growing by each one's own margin already covers
            # every leash: a line between two margined ends needs none of its own.
            for px, py in self._handles.points + self._handles.controls:
                grown = grown.united(
                    QRectF(float(px), float(py), 0.0, 0.0).adjusted(
                        -HANDLES_MARGIN,
                        -HANDLES_MARGIN,
                        HANDLES_MARGIN,
                        HANDLES_MARGIN,
                    )
                )
        caret = self._caret_rect()
        if caret is not None:
            # The light pass sits a device pixel right of the line.
            grown = grown.united(
                caret.adjusted(
                    -SELECTION_OVERLAY_MARGIN,
                    -SELECTION_OVERLAY_MARGIN,
                    SELECTION_OVERLAY_MARGIN,
                    SELECTION_OVERLAY_MARGIN,
                )
            )
        if self._check_marks_bounds is not None:
            # A 9-device-pixel mark is 288 scene units at 1/32.
            grown = grown.united(
                self._check_marks_bounds.adjusted(
                    -CHECK_MARK_MARGIN, -CHECK_MARK_MARGIN, CHECK_MARK_MARGIN, CHECK_MARK_MARGIN
                )
            )
        return grown

    @staticmethod
    def _frame_rect(quad) -> QRectF:
        """The quad's own extent, in scene coordinates and without rounding.

        Plain geometry, kept out of `boundingRect` so it can be asserted on
        directly, the same seam `_block_rect` is. `Quad.bounding_rect()` is
        deliberately not used: that rounds outward to whole *pixels* for the
        resampler's benefit, and this wants the float extent the frame is
        actually drawn at.
        """
        xs = [corner.x for corner in quad.corners]
        ys = [corner.y for corner in quad.corners]
        return QRectF(
            min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)
        )

    @staticmethod
    def _block_rect(block) -> QRectF:
        rect = block.rect
        return QRectF(
            float(rect.x), float(rect.y), float(rect.w), float(rect.h)
        )

    # ------------------------------------------------------------------
    # Painting
    # ------------------------------------------------------------------

    def paint(self, painter: QPainter, option, widget=None) -> None:
        if self._compositor is None or self.image_size.is_empty:
            return
        with perf_trace.phase("repaint"):
            self._paint_item(painter, option, widget)

    def _paint_item(self, painter: QPainter, option, widget) -> None:
        size = self.image_size
        scale = self._current_scale(painter)
        image_rect = QRectF(0.0, 0.0, float(size.w), float(size.h))
        # The device pixels the centre copy fills, which the extent outline
        # frames: the checkerboard's own fill, joined below 1:1 by the proxy's.
        filled = painter.deviceTransform().mapRect(image_rect).toRect()

        # exposedRect is what is actually on screen. Every paint below is
        # clipped to it: for the grid that is not an optimisation but a
        # correctness matter, since drawing every line of a 5000-pixel canvas
        # is 10,000 line calls per frame.
        #
        # Two of them while the ring is showing. `exposed_all` covers every
        # copy and drives the checkerboard and the image blits;
        # `exposed_centre` is the real document alone and drives the pixel
        # grid and the extent outline, which mark the one editable copy.
        exposed_all = option.exposedRect.intersected(self._tiled_rect(size))
        exposed_centre = option.exposedRect.intersected(image_rect)
        # The document itself cannot paint outside its own extent, so an
        # exposed area entirely off-image skips all of it, but not the
        # selection below, which is drawn on the boundary and so has half a
        # hairline to put there.
        if not exposed_all.isEmpty():
            # Over the whole ring, not the centre alone: a transparent sprite
            # whose ghosts showed the plain backdrop while its centre showed
            # checks would read as the ghosts being a different image.
            with perf_trace.repaint_phase("checkerboard"):
                self._paint_checkerboard(painter, exposed_all)

            painter.setRenderHint(QPainter.Antialiasing, False)

            smooth = self._wants_smooth(scale)
            self._paint_reference(
                painter, ReferencePlacement.UNDER, image_rect, exposed_centre, smooth
            )
            visible = self._visible_origins(size, option.exposedRect)
            try:
                # Fetched inside paint() and used there, like composite().
                frames = self._frame_view_layers() if visible else None
                # composite() inside paint(), used immediately, never stored.
                # See the module docstring.
                if scale < 1.0:
                    with perf_trace.repaint_phase("minified"):
                        blit = self._paint_minified(
                            painter, image_rect, smooth, visible, frames
                        )
                    if blit is not None:
                        # Tiled, the copies step by the proxy and the
                        # checkerboard is the ring's, so the proxy is all of it.
                        filled = blit if self.ring_shown else filled.united(blit)
                elif visible:
                    # Nearest-neighbour at or above 1:1 by default, since sprite
                    # work lives at 400-800%, where any smoothing is exactly
                    # wrong. `smooth` overrides this under the "smooth" setting,
                    # and under "auto" at a `FRACTIONAL_STEPS` step.
                    painter.setRenderHint(QPainter.SmoothPixmapTransform, smooth)
                    exposed = option.exposedRect
                    # In Frame View the ghosts go down first, at their own
                    # opacity, and the shown frame stands in for the composite
                    # below: it is what the preview is drawn over, and what
                    # shows wherever the preview does not reach.
                    for image, opacity in [] if frames is None else frames[:-1]:
                        painter.setOpacity(opacity)
                        self._blit(
                            painter, image, image_rect, image_rect, visible, exposed, smooth
                        )
                    painter.setOpacity(1.0)
                    # The preview is rendered over the exposed window alone and
                    # blitted in its place: at or above 1:1 that window is
                    # already viewport-bounded, since this item sets
                    # `ItemUsesExtendedStyleOption`, so the transform never runs
                    # on more pixels than are on screen.
                    #
                    # **Except while the tiling ring is showing**, where the
                    # whole image is used instead. Each copy is drawn by
                    # translating one blit, so a window narrowed to the centre's
                    # own exposed area leaves every ghost with holes wherever
                    # its exposed part falls outside that, and leaves them
                    # un-previewed entirely when the centre is off screen. A
                    # tiled document is a texture being checked for seams, so
                    # it is small and the whole-image window costs little.
                    preview_rect = (
                        Rect(0, 0, size.w, size.h)
                        if len(visible) > 1
                        else self._exposed_document_rect(exposed_centre, size)
                    )
                    preview = (
                        None if preview_rect is None else self._preview_image(preview_rect)
                    )
                    if preview is not None and preview[2] != 1:
                        # A minified proxy left over from before a zoom-in: no fit.
                        preview = None
                    blits = []
                    if preview is None or preview[1] != preview_rect:
                        # Under an older window while its rebuild is in flight,
                        # so whatever the old window does not cover shows the
                        # image.
                        if frames is None:
                            # Through the display remap over the same window
                            # the preview uses; the whole image with none set.
                            with perf_trace.repaint_phase("composite"):
                                underlay, shown, stamp = self._display_composite(
                                    preview_rect or Rect(0, 0, size.w, size.h)
                                )
                            blits.append(
                                (
                                    underlay,
                                    QRectF(0.0, 0.0, float(shown.w), float(shown.h)),
                                    QRectF(
                                        float(shown.x),
                                        float(shown.y),
                                        float(shown.w),
                                        float(shown.h),
                                    ),
                                    stamp,
                                )
                            )
                        else:
                            blits.append((frames[-1][0], image_rect, image_rect, None))
                    if preview is not None:
                        self._note_preview_shown()
                        built = preview[1]
                        blits.append(
                            (
                                preview[0],
                                QRectF(0.0, 0.0, float(built.w), float(built.h)),
                                QRectF(
                                    float(built.x), float(built.y), float(built.w), float(built.h)
                                ),
                                None,
                            )
                        )
                    with perf_trace.repaint_phase("blit"):
                        for image, source, dest, stamp in blits:
                            self._blit(
                                painter, image, source, dest, visible, exposed, smooth, stamp
                            )
            finally:
                # Drawn, or abandoned mid-draw: frames the byte budget could
                # not keep may go now either way.
                frames = None
                self._frame_cache.release()
            self._paint_reference(
                painter, ReferencePlacement.OVER, image_rect, exposed_centre, smooth
            )

        # Two `overlays` per repaint, either side of the selection.
        with perf_trace.repaint_phase("overlays"):
            if not exposed_centre.isEmpty():
                if self._grid_enabled and scale >= PIXEL_GRID_MIN_SCALE:
                    self._paint_pixel_grid(painter, exposed_centre)
                self._paint_extent_outline(painter, filled)

            # Above the image and below the overlays: floating pixels are content,
            # so an outline drawn over them has to stay legible against them.
            self._paint_floating(painter, option.exposedRect, scale)
        # Un-intersected with `image_rect` on purpose: the selection is
        # painted past the `exposed.isEmpty()` guard above because it
        # strokes *on* the image boundary, so narrowing it to the document
        # would clip the half-hairline that lands outside.
        with perf_trace.repaint_phase("selection"):
            self._paint_selection(painter, option.exposedRect, scale)
        with perf_trace.repaint_phase("overlays"):
            self._paint_check_marks(painter, option.exposedRect, scale, widget)
            # Above the band it accompanies: the frame is what the user aims at,
            # and at the identity transform the two trace the same line.
            self._paint_transform_frame(painter, scale)
            self._paint_tiling_lattice(painter, size, option.exposedRect)
            self._paint_symmetry_axes(painter, image_rect, scale)
            self._paint_offset_crosshair(painter, scale)
            self._paint_clone_source(painter, scale)
            self._paint_handles(painter, scale)
            self._paint_text_caret(painter, scale)

    def _visible_origins(
        self, size: Size, exposed: QRectF
    ) -> list[tuple[int, int]]:
        """The copies' scene-space origins, minus the ones off screen.

        Skipping them is what keeps the cost proportional to visible area
        rather than fixed at nine copies: at the zooms sprite work lives at
        (400-800%) a single copy fills the viewport and most of the ring is
        never touched.
        """
        if not self.ring_shown:
            return [(0, 0)] if exposed.intersects(
                QRectF(0.0, 0.0, float(size.w), float(size.h))
            ) else []
        origins = []
        for origin_x, origin_y in tile_origins(size, axes=self.ring_axes):
            tile = QRectF(
                float(origin_x), float(origin_y), float(size.w), float(size.h)
            )
            if exposed.intersects(tile):
                origins.append((origin_x, origin_y))
        return origins

    def _blit(
        self,
        painter: QPainter,
        image: QImage,
        source: QRectF,
        dest: QRectF,
        origins,
        exposed: QRectF,
        smooth: bool,
        stamp=None,
    ) -> None:
        """Draw `source` of `image` over scene rect `dest` at each of
        `origins`, at or above 1:1. `stamp`, when given, names the image's
        content (equal stamps mean equal pixels) and lets sharp rows reuse
        the last paint's enlargement.

        One `drawImage` per origin, hinted `smooth`, everywhere but one case:
        a pixel aspect at a scale where an image pixel's long side is not a
        whole number of device pixels, under the "auto" interpolation, with
        that side at least `SHARP_ROWS_MIN_DEVICE_PX` long and the short side
        whole or at least `SHARP_SHORT_SIDE_MIN_DEVICE_PX`. The long side is
        the height of a tall pixel and the width of a wide one. There a plain
        nearest blit draws uneven rows or columns (5, 5, 5, 5, 4 at 400% and
        6/5) and a smooth one blurs the other axis too, so `_blit_sharp_rows`
        enlarges by whole numbers first and lets bilinear sampling blend only
        the device row or column at each join.

        **The aspect is tested before any scale is read**, so the square view
        is the plain blit at every devicePixelRatio, fractional ones included.
        """
        if (
            not smooth
            and self._pixel_aspect != PIXEL_ASPECT_SQUARE
            and self._zoom_interpolation == "auto"
            and source.size() == dest.size()
            and all(
                value == int(value)
                for value in (source.x(), source.y(), source.width(), source.height())
            )
        ):
            device_sx, device_sy = self._device_scales(painter)
            tall = self._pixel_aspect > 1
            stretched, short = (device_sy, device_sx) if tall else (device_sx, device_sy)
            if (
                row_prescale(stretched) is not None
                and stretched >= SHARP_ROWS_MIN_DEVICE_PX
                and (row_prescale(short) is None or short >= SHARP_SHORT_SIDE_MIN_DEVICE_PX)
            ):
                # Whole stays whole, fractional rounds up, on both axes.
                across = row_prescale(device_sx) or max(1, round(device_sx))
                down = row_prescale(device_sy) or max(1, round(device_sy))
                self._blit_sharp_rows(
                    painter, image, source, dest, origins, exposed, across, down, stamp
                )
                return
        if stamp is not None:
            # The composite took the plain path, so nothing kept will be reused.
            self._sharp_rows_cache = {}
        painter.setRenderHint(QPainter.SmoothPixmapTransform, smooth)
        for origin_x, origin_y in origins:
            painter.drawImage(dest.translated(origin_x, origin_y), image, source)

    def _blit_sharp_rows(
        self,
        painter: QPainter,
        image: QImage,
        source: QRectF,
        dest: QRectF,
        origins,
        exposed: QRectF,
        across: int,
        down: int,
        stamp=None,
    ) -> None:
        """`_blit`'s sharp rows: crop to what is exposed, enlarge the crop by
        whole numbers (`across` and `down`: each axis's device scale itself
        when that is whole, else rounded up), then draw it smoothed. The same
        method draws sharp columns for a wide pixel; nothing in it knows which
        axis is the stretched one.

        Along a whole device scale, the remaining scale is exactly 1, so
        bilinear sampling lands on pixel centres and blurs nothing. Along the
        stretched axis, and along a fractional one (3.75 at 300% and dpr
        1.25), it is between about 0.83 and 1, which blends at most the one
        device row or column straddling each join.
        (Measured on Qt 5: while it shrinks rows, Qt's bilinear path still
        weighs the next column by 1/256 at each column join, so one device
        column per image column can read one level off, 254 for 255. Drawing
        in raw device pixels does not change it.)

        **The crop comes first** because the source is usually far more than
        is on screen (the whole composite, the whole image under the tile
        ring), and enlarging that is hundreds of megabytes per paint at 32x.
        Snapping it outward to whole image pixels is all the room it needs:
        the enlargement is only ever shrunk on the way to the screen, never
        stretched, so every bilinear tap of a visible device pixel lands
        inside the crop, and a device pixel is the same however the exposed
        window moves. Origins whose crops cut the same source rect share one
        enlargement.

        **With a `stamp`, the enlargements are kept for the next paint**,
        which the selection ants repaint eight times a second with nothing
        moved. Measured over a 1600x1200 viewport at dpr 2, the view on added
        up to 14 ms a paint uncached, about 4 ms of it enlarging, and still 6
        to 11 ms on a kept enlargement: that remainder is Qt's smoothed draw,
        which no cache removes. At dpr 1 it adds 1.5 to 3.5 ms. Only the
        composite carries a stamp: a preview or Frame View buffer is
        rewritten without one.
        """
        width, height = int(dest.width()), int(dest.height())
        sx, sy = int(source.x()), int(source.y())
        kept = self._sharp_rows_cache if stamp is not None else {}
        enlarged: dict = {}
        painter.setRenderHint(QPainter.SmoothPixmapTransform, True)
        for origin_x, origin_y in origins:
            placed = dest.translated(origin_x, origin_y)
            local = placed.intersected(exposed).translated(-placed.x(), -placed.y())
            if local.isEmpty():
                continue
            left, right = math.floor(local.left()), math.ceil(local.right())
            top, bottom = math.floor(local.top()), math.ceil(local.bottom())
            left, top = max(0, left), max(0, top)
            right, bottom = min(width, right), min(height, bottom)
            if right <= left or bottom <= top:
                continue
            crop = (sx + left, sy + top, right - left, bottom - top)
            key = (stamp, crop, across, down)
            big = enlarged.get(key)
            if big is None:
                big = kept.get(key)
            if big is None:
                big = image.copy(QRect(*crop)).scaled(
                    crop[2] * across, crop[3] * down, Qt.IgnoreAspectRatio, Qt.FastTransformation
                )
            enlarged[key] = big
            painter.drawImage(
                QRectF(placed.x() + left, placed.y() + top, crop[2], crop[3]),
                big,
                QRectF(0.0, 0.0, float(big.width()), float(big.height())),
            )
        if stamp is not None:
            # Only what this paint used, so a pan cannot pile up old crops.
            self._sharp_rows_cache = enlarged
        # Leave the hint as the plain path would have: everything else at
        # this scale under "auto" is drawn nearest.
        painter.setRenderHint(QPainter.SmoothPixmapTransform, False)

    def _paint_minified(
        self,
        painter: QPainter,
        image_rect: QRectF,
        smooth: bool,
        origins: list[tuple[int, int]],
        frames: list[tuple[QImage, float]] | None = None,
    ) -> QRect | None:
        """Draw the image below 1:1 by **reducing it first, then blitting 1:1**.

        `frames` is Frame View's `(image, opacity)` list, bottom first, drawn
        in place of the composite: each is reduced on its own, the same way.

        Returns the device pixels the centre copy's blit covered, or None when
        that copy was not among `origins`. The extent outline frames it, and
        re-deriving the rounding there would be a second rule agreeing with
        this one by luck: the proxy is `round`ed in logical pixels, so at dpr 2
        it can be a device pixel wider or narrower than the checkerboard's fill
        of the same rect (25 px at 2/3 is 34 device columns against 33).

        The obvious thing (hand `drawImage` a minifying transform with
        `SmoothPixmapTransform` on) silently destroys thin features. That
        render hint is bilinear, and bilinear reads a fixed small neighbourhood
        however far you are minifying: at 1/16 each destination pixel covers
        16x16 = 256 source pixels but only 4 are sampled, so anything narrower
        than the sample spacing falls between the taps and is never read at all.
        Measured on a 5000x5000 test image whose 1px rules vanished completely
        by 25% zoom: a scanline there held **two** distinct colours. That is
        what `QImage.scaled(..., SmoothTransformation)` fixes when `smooth` is
        true, below; forcing `FastTransformation` under an explicit "nearest"
        setting reintroduces the same dropped-tap sampling on purpose, the
        same trade the user accepted for the integer steps.

        `QImage.scaled(...)` is a different code path from the render hint,
        despite the similar name, and its `SmoothTransformation` does a proper
        area-weighted reduction. Measured on the same image: detail preserved
        (red-channel standard deviation across a row 18.45 against a flat 0),
        and **2.5 ms against 308 ms** for the equivalent numpy box filter, so
        this is affordable per paint and needs no cache yet.

        It also handles the rational ladder steps (2/5, 2/3, 3/4) for free,
        since it takes arbitrary target dimensions.

        **The reduction is the expensive step, so it runs once and is blitted
        at each origin**, and each ghost steps by the *rounded* scaled size
        from the centre's rounded device origin rather than being mapped and
        rounded on its own. `round(x + w * s) - round(x)` is not always
        `round(w * s)`, so nine independent roundings leave a one-device-pixel
        gap or a duplicated column between adjacent copies, at exactly the
        sub-1:1 zooms this mode gets turned on at. Stepping makes them
        adjacent by construction; the half-pixel a ghost can sit off its true
        scene position is invisible, and the seam is the thing being looked at.
        """
        if not origins:
            return None
        device_rect = painter.transform().mapRect(image_rect)
        # Round position and size together, from the same rect, so the reduced
        # image cannot end up a pixel wider than the space it is drawn into.
        left = round(device_rect.left())
        top = round(device_rect.top())
        width = max(1, round(device_rect.width()))
        height = max(1, round(device_rect.height()))

        # **The exposed rect buys nothing below 1:1**: at fit zoom a large
        # document's exposed rect *is* the whole document, so the preview
        # hangs off this reduction instead, sampling the layers down by
        # `step` and flattening small. That makes it nearest-sampled where
        # the committed render is area-reduced, so it is approximate here and
        # exact at or above 1:1. A spatial preview renders at full size first.
        source = None
        if self._preview is not None:
            size = self.image_size
            step = max(1, min(size.w // max(1, width), size.h // max(1, height)))
            whole = Rect(0, 0, size.w, size.h)
            preview = self._preview_image(whole, step)
            # Any step of the whole document scales to fit; an exposed window
            # left over from before a zoom-out does not.
            if preview is not None and preview[1] == whole:
                source = preview[0]
                self._note_preview_shown()
        if frames is None:
            if source is None:
                size = self.image_size
                with perf_trace.repaint_phase("composite"):
                    source = self._display_composite(Rect(0, 0, size.w, size.h))[0]
            frames = [(source, 1.0)]
        elif source is not None:
            # Built for the shown frame alone (`_preview_frame`), so it stands
            # in for that frame; the ghosts reduce as they are.
            frames = frames[:-1] + [(source, frames[-1][1])]
        mode = Qt.SmoothTransformation if smooth else Qt.FastTransformation
        reduced = [
            (image.scaled(width, height, Qt.IgnoreAspectRatio, mode), opacity)
            for image, opacity in frames
        ]

        # Drop to device space to blit 1:1, the same way the checkerboard does.
        # Drawing through the live transform would ask Qt to rescale an already
        # correctly-sized image, reintroducing the resampling this exists to
        # avoid.
        painter.save()
        painter.setWorldTransform(QTransform())
        centre = None
        if (0, 0) in origins:
            proxy = QRectF(left, top, width, height)
            centre = painter.deviceTransform().mapRect(proxy).toRect()
        for image, opacity in reduced:
            painter.setOpacity(opacity)
            for origin_x, origin_y in origins:
                column = round(origin_x / image_rect.width())
                row = round(origin_y / image_rect.height())
                painter.drawImage(
                    QPoint(left + column * width, top + row * height), image
                )
        painter.restore()
        return centre

    @staticmethod
    def _current_scale(painter: QPainter) -> float:
        """The scale of the short side of a pixel in the painter's world
        transform, the smaller of the two axis scales. That is the zoom for
        every pixel aspect: the horizontal scale for square and tall pixels,
        the vertical one for wide pixels.

        Taken from the painter rather than from the view, so the item paints
        correctly whoever is driving it, including `QGraphicsView.render()`
        in tests, which paints at a scale the view does not know about.
        """
        transform = painter.transform()
        return min(abs(transform.m11()), abs(transform.m22()))

    @staticmethod
    def _device_scales(painter: QPainter) -> tuple[float, float]:
        """Scene to device pixels across and down, `(m11, m22)` of the
        painter's device transform, which carries the devicePixelRatio that
        `painter.transform()` leaves out."""
        transform = painter.deviceTransform()
        return abs(transform.m11()), abs(transform.m22())

    def _paint_checkerboard(self, painter: QPainter, exposed: QRectF) -> None:
        """Fill `exposed` with the transparency checkerboard, in **device**
        space so the cells stay a constant size on screen.

        The transform gymnastics are the price of that: the clip is set while
        the world transform still maps scene to device, then the transform is
        dropped so the brush tiles in device pixels. Qt keeps the clip in
        device coordinates internally, so it survives the reset.

        **The brush origin is the viewport's, deliberately**: the pattern is
        pinned to the screen, so the image slides over a stationary
        checkerboard when you pan or zoom. That motion is what makes it
        unmistakably not image content; see CHECKER_SIZE for the two attempts
        this conclusion cost.

        This is only sound because the view uses FullViewportUpdate. Under
        Qt's default blit-on-scroll a viewport-pinned pattern smears, because
        the blitted half moves with the content and the repainted half does
        not.
        """
        painter.save()
        painter.setClipRect(exposed, Qt.IntersectClip)
        device_rect = painter.transform().mapRect(exposed)
        painter.setWorldTransform(QTransform())
        painter.setBrushOrigin(QPoint(0, 0))
        painter.fillRect(device_rect, QBrush(checker_pixmap()))
        painter.restore()

    def _paint_pixel_grid(self, painter: QPainter, exposed: QRectF) -> None:
        """One line per image-pixel boundary, clipped to what is on screen.

        A cosmetic pen (width 0) is exactly one device pixel at any zoom,
        which is the only width that stays a hairline as you zoom in.
        """
        painter.save()
        painter.setRenderHint(QPainter.Antialiasing, False)
        pen = QPen(themes.active().canvas.pixel_grid, 0)
        pen.setCosmetic(True)
        painter.setPen(pen)

        # math.floor, never int(): int() truncates toward zero, so it is wrong
        # for the negative coordinates the overscroll margin makes reachable.
        left = math.floor(exposed.left())
        right = math.ceil(exposed.right())
        top = math.floor(exposed.top())
        bottom = math.ceil(exposed.bottom())

        for x in range(left, right + 1):
            painter.drawLine(QPoint(x, top), QPoint(x, bottom))
        for y in range(top, bottom + 1):
            painter.drawLine(QPoint(left, y), QPoint(right, y))
        painter.restore()

    def _paint_extent_outline(self, painter: QPainter, filled: QRect) -> None:
        """Frame `filled`, the device pixels this paint put the image on, with
        a line one device pixel wide just outside it on all four sides.

        **Outside, and in device space, because a line on the boundary tints
        the image.** Qt's aliased rasteriser puts a line at coordinate `x` on
        device column `floor(x)`, so a rect stroked on the image's own edge
        covers its first row and column at every zoom, and its last ones
        wherever the scaled size is fractional. A pixel editor that darkens a
        real row and column at 1:1 is hiding them.

        The transform is dropped one step further than the checkerboard's, to
        raw device pixels, so the frame is exact at a devicePixelRatio of 2 as
        well as 1. The clip is kept in device coordinates and survives that.

        **Four filled strips, not a stroked rect.** A stroke is right while the
        whole rect is in view and wrong once it overflows the viewport, which
        is every image at a working zoom: measured on a 360x480 image at 800%,
        the top-left corner pixel was blended twice and the bottom-right one
        not drawn. The strips share no pixel, so the translucent colour lands
        on each exactly once.
        """
        painter.save()
        painter.setRenderHint(QPainter.Antialiasing, False)
        painter.setWorldTransform(QTransform())
        painter.setWorldTransform(painter.deviceTransform().inverted()[0])
        colour = themes.active().canvas.extent_outline
        left, top = filled.left() - 1, filled.top() - 1
        width, height = filled.width(), filled.height()
        # Top and bottom carry the corners; left and right fit between them.
        painter.fillRect(QRect(left, top, width + 2, 1), colour)
        painter.fillRect(QRect(left, top + height + 1, width + 2, 1), colour)
        painter.fillRect(QRect(left, top + 1, 1, height), colour)
        painter.fillRect(QRect(left + width + 1, top + 1, 1, height), colour)
        painter.restore()

    def _selection_path(self, selection, window, reduction=1) -> QPainterPath:
        """The outline path for a selection over the bounds-relative `window`,
        in the selection's own frame: drawn translated to its bounds' corner.

        **The mask's actual boundary, not its bounding box.** A box was exact
        while only rectangles existed and is a lie for a lasso, and it would be
        a lie in two places at once, since the wash covers the same region.

        A plain rectangle is four lines, so it is built rather than cached,
        and it keeps out of the two slots the traced masks need.
        """
        if selection.packed is None and selection.coverage is None:
            return trace_local(selection, window, reduction).path
        return self._band_raster(selection, window, reduction).trace.path

    def _band_raster(self, selection, window: Rect, reduction: int) -> _BandRaster:
        """The cached trace of `selection` over the bounds-relative `window`,
        and the reduced mask both the ants and the wash are drawn from.

        Keyed on the identity of the selection's mask arrays, the bounds'
        size, the window and the step, **not on where the selection is**.
        Identity is sound because the arrays are frozen, and it is what makes
        the key free to check; the window has to join it because the path is
        not a property of the selection alone. Without a cache a wand
        selection would be retraced on every ant tick, 125 ms apart, for as
        long as it stayed selected; without the window in the key a pan would
        keep handing back a path traced for where the view used to be.

        Leaving the position out is what lets a drag hit: the bounds tool's
        translate shares the arrays (`Selection.translated`), and in the
        selection's own frame a moved shape reduces and traces identically.
        At fit zoom on 5000x5000 that took a bounds-tool drag's repaint from
        about 33 ms for a hard ellipse and 55 ms for a feather down to the
        at-rest cost. At 1:1 and above the window itself moves relative to
        the bounds during a drag, so misses continue there, at a few ms each.

        The window is tile-quantised by the time it arrives, so an ordinary
        scroll asks for the same one and hits.

        **On an identity miss, equal masks still hit.** Move builds its band
        from fresh arrays on every mouse-move, equal in content, so identity
        never matches there. Only when the size, window and step already agree
        is `packed` compared by content, which costs about 0.14 ms on a
        5000x5000 mask against a trace of about 20 ms at fit. Never hashed:
        a still band's paint is an identity check and nothing more. A feather's
        levels are not carried across such a hit unless its coverage is the
        very same array (`_BandRaster.shared_with`).
        """
        for index, entry in enumerate(self._band_cache):
            if entry.fits(selection, window, reduction):
                if index:
                    self._band_cache.insert(0, self._band_cache.pop(index))
                return entry
        entry = self._equal_band(selection, window, reduction)
        if entry is None:
            entry = _BandRaster(
                selection, window, reduction, trace_local(selection, window, reduction)
            )
        # Two entries, because two bands can paint in one pass: a committed
        # selection and the preview over it. Both use the same window and the
        # same reduction in that pass, so two suffices; one slot would thrash
        # between them and cache nothing. A hit moves to the front, so a band
        # that misses every paint (a drag) cannot evict one that hits.
        self._band_cache = [entry] + self._band_cache[:1]
        return entry

    def _equal_band(self, selection, window: Rect, step: int) -> _BandRaster | None:
        """A cached trace of a mask equal to `selection`'s, as its own entry,
        or None. A feathered rectangle has no mask, so two of the same size
        trace the same rectangle."""
        packed = selection.packed
        size = (selection.bounds.w, selection.bounds.h)
        for entry in self._band_cache:
            if entry.size != size or entry.window != window or entry.step != step:
                continue
            if packed is None or entry.packed is None:
                same = packed is None and entry.packed is None
            else:
                same = np.array_equal(entry.packed, packed)
            if same:
                return entry.shared_with(selection)
        return None

    def _outline_window(self, selection, exposed: QRectF) -> Rect:
        """The bounds-relative window a band is traced over: the exposed cells
        grown by one dash period and rounded out to the tile, clipped to the
        selection.

        **Quantised in the selection's frame, not the document's**, as
        `_floating_window` does for a floating block and for the same reason:
        the cache key is bounds-relative, and a window rounded on the
        document's tile grid would shift relative to the bounds whenever a
        drag crossed a tile line.
        """
        bounds = selection.bounds
        return cell_window(
            exposed.left() - bounds.x,
            exposed.top() - bounds.y,
            exposed.right() - bounds.x,
            exposed.bottom() - bounds.y,
            Rect(0, 0, bounds.w, bounds.h),
            margin=ANTS_WINDOW_MARGIN,
            tile=ANTS_WINDOW_TILE,
        )

    def _shade_for(self, alpha: int | None) -> QColor | None:
        """The wash colour at `alpha`, or None if shading is switched off.

        The stored colour carries its own alpha from the settings layer and it
        is deliberately ignored here: the two overlays want the *same* hue at
        two different strengths, so a user picking a colour is picking a hue
        rather than re-tuning both washes by hand.

        `alpha` of None is a caller saying this particular band wants no wash,
        which is a different question from the user having switched shading
        off, and both answers are the same colour: none.
        """
        if alpha is None or self._shade_colour is None:
            return None
        shade = QColor(self._shade_colour)
        shade.setAlpha(alpha)
        return shade

    def _paint_wash(
        self,
        painter: QPainter,
        selection,
        shade: QColor,
        exposed: QRectF,
        reduction: int,
    ) -> None:
        """The selected cells themselves, tinted, clipped to what is on screen.

        **A raster, not a filled path.** One `addRect` per run of selected
        cells is 524,288 rectangles for a 1024x1024 dithered mask, and
        `fillPath` on that costs 420 ms *per repaint* against 1.3 ms for this,
        with the ant timer asking for a repaint every 125 ms. The old path is
        kept as `_run_rect_path`, as the slow obviously-correct reference the
        equivalence test compares against.

        `fillRect` on the bounding box is not an option and never was: it would
        tint a region the ants say is not selected.

        **A feathered selection washes at its coverage**, so the wash fades out
        past the ants, which trace the 50% edge. That faint tail is the feather
        being shown, not the two disagreeing.

        **Read from the band cache, never rebuilt per paint.** At fit zoom on a
        5000x5000 selection, reducing the exposed mask again on every paint
        put a still selection's repaint at about 17 ms for a hard ellipse and
        35 ms for a feather, against 2 ms for a rectangle (measured, best of
        three), paid on every 125 ms ant tick with nothing moving. The
        wash now tints the interior of the very reduced mask the outline was
        traced from, over the outline's window, so the two agree by being one
        array rather than two reductions kept in step. What remains per paint
        is expanding that array through the shade colour.

        Called in scene coordinates and drawn in the selection's own frame,
        the one the cached raster is in, through a translate of its own.
        """
        window = self._outline_window(selection, exposed)
        if window.is_empty:
            return
        bounds = selection.bounds
        painter.save()
        painter.translate(float(bounds.x), float(bounds.y))
        try:
            self._paint_local_wash(painter, selection, shade, window, reduction)
        finally:
            painter.restore()

    def _paint_local_wash(
        self, painter: QPainter, selection, shade: QColor, window: Rect, step: int
    ) -> None:
        """`_paint_wash` over the bounds-relative `window`, with the painter
        already in the selection's frame."""
        if selection.packed is None and selection.coverage is None:
            # A plain rectangle has nothing per-cell to say, so one filled
            # rect is the whole answer and no buffer is allocated.
            painter.fillRect(
                QRectF(float(window.x), float(window.y), float(window.w), float(window.h)),
                shade,
            )
            return

        band = self._band_raster(selection, window, step)
        region = band.trace.region
        if region.is_empty:
            return
        target = QRectF(
            float(region.x), float(region.y), float(region.w), float(region.h)
        )

        if selection.coverage is not None:
            # A feather fades the wash by its coverage, max-reduced so that a
            # block the ants enclose (any cell at 50%) never washes below half.
            if band.levels is None:
                bounds = selection.bounds
                band.levels = reduce_max(
                    selection.coverage_window(region.translated(bounds.x, bounds.y)),
                    step,
                )
            self._draw_wash_buffer(
                painter, target, _premultiplied_ramp(shade)[band.levels]
            )
            return

        # Below 1:1 the buffer is the *reduced* mask, which is what keeps it
        # bounded: at zoom-to-fit the whole document is exposed, so an
        # unreduced buffer for a 5000x5000 selection is 100 MB of uint32 per
        # repaint.
        self._draw_wash_buffer(
            painter,
            target,
            np.where(
                band.trace.padded[1:-1, 1:-1],
                _premultiplied_argb(shade),
                np.uint32(0),
            ),
        )

    def _draw_wash_buffer(
        self, painter: QPainter, target: QRectF, pixels: np.ndarray
    ) -> None:
        """Copy packed premultiplied `pixels` into the wash buffer and draw it
        over `target`, one buffer cell per reduced block."""
        height, width = pixels.shape
        buffer = self._wash_buffer
        if buffer is None:
            buffer = self._wash_buffer = ArgbBuffer(Size(width, height))
        else:
            buffer.resize(Size(width, height))
        np.copyto(buffer.array, pixels)

        source = QRectF(0.0, 0.0, float(width), float(height))
        # Nearest even when magnifying the reduced buffer back up: a smoothed
        # edge would tint cells the ants say are outside the selection, which
        # is the one thing this wash must not do.
        painter.setRenderHint(QPainter.SmoothPixmapTransform, False)
        painter.drawImage(target, buffer.image, source)

    def _paint_band(
        self,
        painter: QPainter,
        selection,
        *,
        shade_alpha: int | None,
        animated: bool,
        exposed: QRectF,
        scale: float,
    ) -> None:
        """One selection outline, with its wash, in scene coordinates.

        **One window for both, the outline's.** The outline is stroked with a
        dash, so it wants a seam clearance and a tile quantum; the wash needs
        neither for itself, but sharing the window is what lets it read the
        outline's cached raster, and the tile quantum is what makes that cache
        hit. The cost is a wash buffer about 1.3x the visible cells, the same
        overshoot the tile gives the trace.

        The outline is cached in the selection's own frame, so it is stroked
        through a translate to the bounds' corner. A cosmetic dash is measured
        along each subpath in device pixels, so the translate cannot move it.
        """
        reduction = trace_reduction(scale)
        outline = self._selection_path(
            selection, self._outline_window(selection, exposed), reduction
        )
        painter.save()
        painter.setRenderHint(QPainter.Antialiasing, False)

        shade = self._shade_for(shade_alpha)
        if shade is not None:
            self._paint_wash(painter, selection, shade, exposed, reduction)

        bounds = selection.bounds
        painter.translate(float(bounds.x), float(bounds.y))
        painter.setBrush(Qt.NoBrush)
        dark = QPen(SELECTION_ANT_DARK, 0)
        dark.setCosmetic(True)
        painter.setPen(dark)
        painter.drawPath(outline)

        light = QPen(SELECTION_ANT_LIGHT, 0)
        light.setCosmetic(True)
        # A cosmetic pen's dash lengths are multiples of its width, and Qt
        # treats a width-0 pen as one device pixel, so these are device
        # pixels, and the ants stay the same size on screen at every zoom.
        light.setDashPattern([SELECTION_ANT_DASH, SELECTION_ANT_DASH])
        light.setDashOffset(float(self._ant_phase) if animated else 0.0)
        painter.setPen(light)
        painter.drawPath(outline)
        painter.restore()

    def _floating_image(self, window: Rect, step: int = 1):
        """The floating piece's pixels over `window` (block-local) as a
        display image, as `(image, covered, step)`, or None with no piece.

        **Only the pixels that reach the screen are converted.** Converting the
        whole block cost about 220 ms per mouse-move for a full-canvas 5000x5000
        truecolour ellipse, and Shapes builds a new block every move, so no
        cache on the arrays alone could save it. Two things bound it: the
        window (a 1:1 viewport shows under 1M of those 25M pixels) and, below
        1:1, `step`, which keeps one pixel in `step` along each axis. Only the
        stride helps at fit zoom, where the window is the whole document.

        **The samples sit on the document's `step` grid, not the block's.**
        Each buffer pixel stands for the `step`x`step` cell whose top-left
        corner is a multiple of `step` in document coordinates, sampled at that
        corner. Shapes moves the block origin every mouse-move, so a block-local
        stride would pick different document pixels per move and the preview
        would shimmer. A cell the block only partly covers (its left or top
        edge off the grid) samples the block's first column or row instead.

        `covered` is the block-local rect the buffer stands for, `window`
        rounded out to whole cells and possibly larger still (see the key
        below), so it can start before the block or run past it; the caller
        blits into it cut down to what is visible, never maps from `window`.

        Converted with the code the compositor already uses (the palette's
        premultiplied LUT for indices, `pack_premultiplied` for RGBA), so a
        floating piece and the committed pixels underneath it cannot disagree
        about colour, which is exactly the comparison the user is making while
        they position it. Held in an `ArgbBuffer` rather than as a bare QImage
        over a numpy array: the buffer keeps the array alive for as long as Qt
        can read it, which a temporary would not.

        **Keyed on `(pixels, mask, step, covered, phase)`, and reused whenever
        the cached cells contain the ones asked for**, not only when they equal
        them. The ants timer repaints every 125 ms while a piece floats, and an
        exact-window key would reconvert on any tick that exposed a sub-rect.
        A Move keeps one `pixels` array for the whole drag and returns a new
        block over it per mouse-move; the window arrives tile-quantised in the
        block's own frame, so a nudge asks for a window the cache already
        covers and a drag reconverts only when it crosses a tile line.
        `phase` is the block origin modulo `step`: a move that changes it moves
        the document grid under the block, so the cached samples are the wrong
        pixels and are rebuilt. Real mouse input rarely does that at an integer
        `1/scale`, where a device pixel is exactly `step` document pixels.

        **The arrays themselves are in the key, and the mask as well as the
        pixels.** Their `id()`s would not do: `id()` is recycled after a
        garbage collection, which is why `Layer` carries an explicit uid, so a
        key of two integers could match a different array that happened to
        land at the same address once the old block was dropped. Holding the
        references keeps the `is` comparison meaning what it reads as and
        costs nothing the buffer was not keeping alive already. The mask is in
        there because the conversion below reads it; nothing today builds two
        blocks sharing pixels and differing in mask, but a key naming only one
        of the two inputs is a cache that can be wrong rather than coarse.
        A feathered piece's coverage is in the key for the same reason: its
        alpha is scaled by it here, and its mask cannot tell two feathers apart.
        So is the palette, by identity (`Palette` compares that way, and every
        edit returns a new one): an indexed piece converts through its LUT, and
        a Move rebased onto a recoloured palette keeps the very same `pixels`.
        So is the display remap's bytes, for an indexed piece: it converts
        through `display_lut` while one is set, and the arrays alone would
        serve the previous light row or cycle phase.
        """
        block = self._floating
        if block is None or block.is_empty:
            return None
        origin = block.origin
        phase = (origin.x % step, origin.y % step)
        cells = self._floating_cells(window, step, phase)
        remap = self._display_remap if block.kind is PixelKind.INDEX8 else None
        remap_bytes = None if remap is None else remap.tobytes()
        cached = self._floating_source
        if (
            cached is None
            or cached[0] is not block.pixels
            or cached[1] is not block.mask
            or cached[5] is not block.coverage
            or cached[6] is not block.palette
            or cached[7] != remap_bytes
            or cached[2] != step
            or cached[4] != phase
            or cached[3].intersect(cells) != cells
        ):
            rows = self._floating_samples(cells.y, cells.bottom, step)
            columns = self._floating_samples(cells.x, cells.right, step)
            if isinstance(rows, np.ndarray) and isinstance(columns, np.ndarray):
                rows, columns = np.ix_(rows, columns)
            buffer = ArgbBuffer(Size(cells.w // step, cells.h // step))
            if block.kind is PixelKind.INDEX8:
                lut = (
                    block.palette.lut_premul
                    if remap is None
                    else display_lut(block.palette, remap)
                )
                buffer.array[...] = lut[block.pixels[rows, columns]]
            elif block.coverage is not None:
                # A copy: the sample can be a view of the shown block's pixels.
                sample = fade_by_coverage(
                    block.pixels[rows, columns], block.coverage[rows, columns]
                )
                buffer.array[...] = pack_premultiplied(sample)
            else:
                buffer.array[...] = pack_premultiplied(block.pixels[rows, columns])
            if block.mask is not None:
                # Outside the mask is nothing at all rather than the pixels
                # that happened to be in the bounding box: a lasso that
                # dragged its whole bounding rectangle would be a rectangle.
                buffer.array[~block.mask[rows, columns]] = 0
            self._floating_buffer = buffer
            self._floating_source = (
                block.pixels,
                block.mask,
                step,
                cells,
                phase,
                block.coverage,
                block.palette,
                remap_bytes,
            )
        assert self._floating_buffer is not None
        return self._floating_buffer.image, self._floating_source[3], step

    @staticmethod
    def _floating_cells(window: Rect, step: int, phase: tuple[int, int]) -> Rect:
        """`window` rounded out to whole `step`x`step` cells of the document
        grid, in block-local coordinates, for a block whose origin modulo
        `step` is `phase`. Unchanged at step 1."""
        # Block-local `c` is on the grid when `c + phase` is a multiple of `step`.
        left = window.x - (window.x + phase[0]) % step
        top = window.y - (window.y + phase[1]) % step
        right = window.right + (-(window.right + phase[0])) % step
        bottom = window.bottom + (-(window.bottom + phase[1])) % step
        return Rect.from_bounds(left, top, right, bottom)

    @staticmethod
    def _floating_samples(start: int, stop: int, step: int):
        """The block-local indices sampling cells `start..stop` along one axis:
        a slice, or an array when the first cell starts before the block.

        That leading cell is only partly the block's, so it samples the
        block's first pixel rather than one that does not exist.
        """
        if start >= 0:
            return slice(start, stop, step)
        samples = np.arange(start, stop, step)
        samples[0] = 0
        return samples

    def _update_if_alive(self) -> None:
        """Repaint, unless this item has been taken out of its scene.

        A delivered preview build's target. An item with no scene is either
        being torn down or is not on screen, and in both cases there is
        nothing to repaint and a live C++ object is not guaranteed.
        """
        try:
            if self.scene() is not None:
                self.update()
        except RuntimeError:
            # The wrapped C++ object went already. Nothing to repaint.
            pass

    @staticmethod
    def _exposed_document_rect(exposed: QRectF, size: Size) -> Rect | None:
        """`exposed` snapped out to whole document pixels and clipped to the
        image, or None when nothing of the document is on screen.

        Snapped outwards rather than rounded, so the window the preview is
        built over always covers every pixel the blit will read: a rect a
        fraction short would leave a hairline of un-previewed composite along
        the edge of the exposed area, which moves as the view scrolls and so
        reads as tearing rather than as a rounding choice.
        """
        left = max(0, int(math.floor(exposed.left())))
        top = max(0, int(math.floor(exposed.top())))
        right = min(size.w, int(math.ceil(exposed.right())))
        bottom = min(size.h, int(math.ceil(exposed.bottom())))
        if right <= left or bottom <= top:
            return None
        return Rect(left, top, right - left, bottom - top)

    def _preview_image(self, rect: Rect, step: int = 1):
        """The previewed composite as `(image, built_rect, built_step)`, or
        None when no preview is set or nothing has been built yet. `step`
        subsamples, for the proxy the minified path draws.

        **Built on a background worker (`ui/preview_worker.py`), never inside
        `paint()`.** A rebuild costs 16 to 309 ms for a plain composite at
        1000x1000 to 2048x2048 (`tools/preview_bench.py`), and seconds for
        Smart Fill, so building here froze the window for that long. A paint
        that wants a key not yet built requests it and blits whatever buffer
        it already has, which is why the answer names the window it was built
        over: while a build is in flight that can be an older rect or step,
        and the caller decides whether it still fits. A preview catching up is
        honest where flicking back to the unedited composite would not be.

        **Cached on the spec's identity plus the rect**, and that cache is not
        an optimisation: the ants timer repaints the whole viewport eight
        times a second and keeps firing inside a modal `exec_()`, so without
        it the preview would be requested on every tick with nothing changed.

        Held in an `ArgbBuffer` for `_floating_image`'s reason: the buffer
        keeps the numpy array alive for as long as Qt can read the QImage,
        which a temporary would not.

        **In Frame View the preview is of the shown frame**, one layer on its
        own (`core/preview.py`'s `frame=`), so the frame's uid is in the key
        too. A buffer built for another frame, or for the whole stack, is
        never handed back: blitting a composite over one frame would paint
        every other frame back in, and the reverse would drop them.

        **An indexed preview is drawn through the display remap**, so an open
        effect dialog never shows unlit colours beside a lit canvas, and the
        remap's bytes are in the key. A buffer built under the previous remap
        is still handed back while the new one builds, the same catching up
        as for a moved window.
        """
        preview = self._preview
        if preview is None or self._compositor is None:
            return None
        frame = self._preview_frame()
        remap = self._display_remap
        if remap is not None and self._compositor.document.kind is PixelKind.INDEX8:
            remap = remap.tobytes()
        else:
            remap = None
        key = (preview, rect, step, frame, remap)
        if self._preview_key != key and self._preview_inflight_key != key:
            self._request_preview(key)
        if self._preview_buffer is None or self._preview_buffer_window is None:
            return None
        built_rect, built_step, built_frame = self._preview_buffer_window
        if built_frame != frame:
            return None
        return self._preview_buffer.image, built_rect, built_step

    def _request_preview(self, key) -> None:
        """Hand the build for `key` to the executor, latest request winning.

        A build still running for the **same spec** is left to finish, since
        it only lost on rect: a Smart Fill spec fills once and crops, so
        cancelling it on a scroll would restart the whole fill. Builds of one
        spec share a token, so a different spec cancels them all at once.
        """
        preview, rect, step, frame, remap = key
        perf_trace.preview_requested(preview_worker.PERF_KEY)
        inflight = self._preview_inflight_key
        token = self._preview_token
        if token is None or inflight is None or inflight[0] is not preview:
            if token is not None:
                token.cancel()
            token = CancelToken()
        self._preview_generation += 1
        generation = self._preview_generation
        self._preview_token = token
        build = self._preview_build(
            preview,
            rect,
            step,
            frame,
            None if remap is None else np.frombuffer(remap, dtype=np.uint8),
        )
        if self._preview_executor is None:
            self._preview_executor = preview_worker.default_executor()

        def on_done(result, error) -> None:
            self._preview_built(generation, key, result, error)

        self._set_inflight(key)
        self._preview_delivering_inline = True
        try:
            self._preview_executor.submit(build, token, on_done)
        finally:
            self._preview_delivering_inline = False

    def _note_preview_shown(self) -> None:
        """A paint is blitting the preview buffer; the first one after a build
        ends the perf trace's wait from request to shown."""
        if self._preview_unshown:
            self._preview_unshown = False
            perf_trace.preview_shown(preview_worker.PERF_KEY)

    def _preview_build(self, preview, rect: Rect, step: int, frame=None, remap=None):
        """The numpy half of a rebuild, safe to run off the GUI thread.
        `frame` is the uid of the one layer Frame View shows, or None.
        `remap` is the display remap an indexed preview is drawn through.

        Returns `(packed, full)`: the premultiplied ARGB32 window, and the
        full-resolution cache entry for a stepped spatial `WindowPreview`, or
        a `LayersPreview` of them (else None), which the GUI thread stores:
        `(spec, {layer uid: full render})`. Nothing here writes to this item.
        """
        document = self._compositor.document
        full = self._preview_full
        size = document.size

        def build():
            used = preview
            entry = None
            parts = _spatial_parts(preview)
            if step > 1 and parts:
                # Each shown part rendered once at full size, cached per uid;
                # under Frame View the other members are not on screen.
                renders = dict(full[1]) if full is not None and full[0] is preview else {}
                cropping = []
                for part in parts:
                    if frame is not None and part.layer_uid != frame:
                        cropping.append(part)
                        continue
                    if part.layer_uid not in renders:
                        renders[part.layer_uid] = part.render(Rect(0, 0, size.w, size.h))
                    cropping.append(_cropping(part, renders[part.layer_uid]))
                entry = (preview, renders)
                if isinstance(preview, LayersPreview):
                    used = LayersPreview(tuple(cropping))
                else:
                    used = cropping[0]
            if document.palette is not None:
                # Every layer, through the previewed palette: a palette edit
                # reaches them all, so the active layer alone is wrong.
                indices, palette = previewed_indices(
                    document, used, rect, step=step, frame=frame
                )
                # Through the previewed palette's own LUT, remapped.
                lut = palette.lut_premul if remap is None else display_lut(palette, remap)
                packed = lut[indices]
            else:
                # Packed here rather than inside `previewed_window`, which
                # returns straight RGBA: a straight-RGB transform run over
                # premultiplied channels is exact only at alpha 0 and 255.
                packed = pack_premultiplied(
                    previewed_window(document, used, rect, step=step, frame=frame)
                )
            return packed, entry

        return build

    def _preview_built(self, generation: int, key, result, error) -> None:
        """A build's result, on the GUI thread. Anything stale is dropped."""
        if generation != self._preview_generation:
            return
        self._preview_token = None
        self._set_inflight(None)
        if error is not None:
            if isinstance(error, Cancelled):
                return
            raise error
        with perf_trace.preview_gui(preview_worker.PERF_KEY):
            packed, entry = result
            if entry is not None and entry[0] is self._preview:
                self._preview_full = entry
            # Allocated here, on the GUI thread, never on the worker.
            buffer = ArgbBuffer(Size(packed.shape[1], packed.shape[0]))
            buffer.array[...] = packed
            self._preview_buffer = buffer
            self._preview_buffer_window = (key[1], key[2], key[3])
            self._preview_key = key
            # The paint that first blits it ends the trace's request-to-shown wait.
            self._preview_unshown = True
        if not self._preview_delivering_inline:
            perf_trace.repaint_cause("preview")
            self._update_if_alive()

    @staticmethod
    def _visible_floating_regions(
        full_rect: QRectF, image_size: Size
    ) -> tuple[QRectF, QRectF] | None:
        """The (dest, source) sub-rects for a floating piece clipped live to
        the document: dest in scene coordinates, source in the piece's own
        local pixel space. `None` when none of it is on the image.

        A pure function of its inputs, kept separate from `_paint_floating` so
        the clip decision has a seam a test can hit directly rather than
        needing to render a frame and measure ink, the same reasoning that
        keeps `_block_rect`/`_selection_rect` as plain geometry.
        """
        doc_rect = QRectF(0.0, 0.0, float(image_size.w), float(image_size.h))
        visible = full_rect.intersected(doc_rect)
        if visible.isEmpty():
            return None
        source = QRectF(
            visible.x() - full_rect.x(),
            visible.y() - full_rect.y(),
            visible.width(),
            visible.height(),
        )
        return visible, source

    @staticmethod
    def _floating_window(
        block_rect: Rect, exposed: QRectF, image_size: Size, scale: float
    ) -> tuple[Rect, int] | None:
        """The block-local `(window, step)` of a floating piece worth
        converting for this paint, or None when none of it is on screen.

        The window is the part of the block that is both exposed and on the
        document, grown by the ants' seam margin and rounded out to their
        tile, **quantised in the block's own frame rather than the
        document's**. A Move shifts the block under a
        still view; on a document-aligned grid the block-local window then
        shifts by the same pixel every mouse-move and never fits the cached
        one, where on the block's own grid a nudge quantises to the same tile.

        `step` is the sampling stride, `floor(1 / scale)` below 1:1 and 1 at
        or above it: at fit zoom the exposed rect is the whole document, so a
        window alone bounds nothing there and only a stride can. One pixel
        per cell is the same nearest sampling `drawImage` through a minifying
        transform with smoothing off already did, so no fidelity is lost.

        A pure function of its inputs, like `_visible_floating_regions`, so
        the decision is testable without rendering a frame.
        """
        if exposed.isEmpty():
            return None
        shown = block_rect.intersect(Rect.from_size(image_size))
        if shown.is_empty:
            return None
        dx, dy = block_rect.x, block_rect.y
        window = cell_window(
            exposed.left() - dx,
            exposed.top() - dy,
            exposed.right() - dx,
            exposed.bottom() - dy,
            shown.translated(-dx, -dy),
            margin=ANTS_WINDOW_MARGIN,
            tile=ANTS_WINDOW_TILE,
        )
        if window.is_empty:
            return None
        step = max(1, math.floor(1.0 / scale)) if scale > 0 else 1
        return window, step

    def _paint_floating(self, painter: QPainter, exposed: QRectF, scale: float) -> None:
        """Draw the piece being moved, clipped to the document while it drags.

        **Clipped live, not just at commit.** `clipboard.stamp` already clips
        content dragged past the edge when the piece lands; drawing the
        unclipped rect while it is still moving would show pixels the commit
        is about to discard, which reads as the drag and the drop disagreeing
        about where the edge is. The piece's full extent still grows
        `boundingRect`: Qt has to know the region *might* need a repaint even
        where nothing is drawn into it, such as the moment the piece re-enters
        the image from off-canvas.

        **The buffer can cover more than this paint needs, and sit partly off
        the document**: a cached window is reused while it contains the one
        asked for, and was clipped to the document at wherever the block was
        when it was built. Below 1:1 each buffer pixel stands for a whole
        `step`x`step` cell, and the cells at the block's edges reach past it.
        So the blit is the buffer's cells cut down to the live visible part,
        with the source rect cut to match (fractional below 1:1).

        **Cut, not clipped**: Qt rounds a fractional clip rect out to whole
        device pixels, so at 1/4 on a document 801 wide the last cell showed a
        device column past the document's edge.
        """
        block = self._floating
        if block is None or block.is_empty:
            return
        regions = self._visible_floating_regions(
            self._block_rect(block), self.image_size
        )
        if regions is None:
            return
        visible = regions[0]
        needed = self._floating_window(block.rect, exposed, self.image_size, scale)
        if needed is None:
            return
        built = self._floating_image(*needed)
        if built is None:
            return
        image, covered, step = built
        if image.isNull():
            return
        origin = block.origin
        cells = QRectF(
            float(origin.x + covered.x),
            float(origin.y + covered.y),
            float(covered.w),
            float(covered.h),
        )
        dest = cells.intersected(visible)
        if dest.isEmpty():
            return
        source = QRectF(
            (dest.x() - cells.x()) / step,
            (dest.y() - cells.y()) / step,
            dest.width() / step,
            dest.height() / step,
        )
        painter.save()
        painter.setRenderHint(QPainter.Antialiasing, False)
        if step == 1:
            self._blit(painter, image, source, dest, [(0, 0)], exposed, False)
        else:
            painter.setRenderHint(QPainter.SmoothPixmapTransform, False)
            painter.drawImage(dest, image, source)
        painter.restore()

    def _paint_symmetry_axes(self, painter: QPainter, image_rect: QRectF, scale: float) -> None:
        """The mirror painting lines over the real image only, then each
        one's knobs outside it.

        At `x2 / 2` and `y2 / 2` in scene coordinates, `axes.lines` of the
        document's size: the centre while unmoved, through the middle of a
        column on an odd value, which mirrors onto itself, and on a pixel
        edge on an even one. Drawn whatever the active tool, since a hidden
        mode is worse than a visible one the tool ignores. The lines are
        clipped to the image, so the ghosts of the tiling ring show none; the
        knobs are not, and `boundingRect` grows to hold them.
        """
        symmetry = self._symmetry
        if not self._shows_knobs(symmetry):
            return  # tiling alone has no axis to draw
        x2, y2 = symmetry.axes.lines(self._document_size())
        line_x = image_rect.left() + x2 / 2.0
        line_y = image_rect.top() + y2 / 2.0
        painter.save()
        painter.setClipRect(image_rect, Qt.IntersectClip)
        painter.setRenderHint(QPainter.Antialiasing, False)
        for colour, width in (
            (SELECTION_ANT_DARK, 3),
            (SELECTION_ANT_LIGHT, 1),
        ):
            pen = QPen(colour, width)
            pen.setCosmetic(True)
            pen.setCapStyle(Qt.FlatCap)
            painter.setPen(pen)
            if symmetry.horizontal:
                painter.drawLine(
                    QPointF(line_x, image_rect.top()),
                    QPointF(line_x, image_rect.bottom()),
                )
            if symmetry.vertical:
                painter.drawLine(
                    QPointF(image_rect.left(), line_y),
                    QPointF(image_rect.right(), line_y),
                )
        painter.restore()
        self._paint_mirror_knobs(painter, scale)

    def _paint_mirror_knobs(self, painter: QPainter, scale: float) -> None:
        """A triangle in each of `_mirror_knobs`' rects, its tip at the image
        edge on the line, in the ants' two pens: a dark backing pen, then the
        light fill drawn over its inner half, so a rim shows on any artwork."""
        knobs = self._mirror_knobs(scale)
        if not knobs:
            return
        painter.save()
        painter.setRenderHint(QPainter.Antialiasing, False)
        backing = QPen(SELECTION_ANT_DARK, MIRROR_KNOB_PEN_PX)
        backing.setCosmetic(True)
        # Bevelled, so no corner reaches past half the pen: a miter would at
        # these angles, and outrun `MIRROR_KNOB_MARGIN`.
        backing.setJoinStyle(Qt.BevelJoin)
        passes = (
            (backing, QBrush(SELECTION_ANT_DARK)),
            (QPen(Qt.NoPen), QBrush(SELECTION_ANT_LIGHT)),
        )
        for pen, brush in passes:
            painter.setPen(pen)
            painter.setBrush(brush)
            for _axis, end, rect in knobs:
                painter.drawPolygon(self._knob_triangle(end, rect))
        painter.restore()

    @staticmethod
    def _knob_triangle(end: str, rect: QRectF) -> QPolygonF:
        """The triangle filling `rect` whose tip points at the image: down
        from above, up from below, right from the left and left from the
        right."""
        middle = rect.center()
        corners = {
            "top": (rect.topLeft(), rect.topRight(), QPointF(middle.x(), rect.bottom())),
            "bottom": (rect.bottomLeft(), rect.bottomRight(), QPointF(middle.x(), rect.top())),
            "left": (rect.topLeft(), rect.bottomLeft(), QPointF(rect.right(), middle.y())),
            "right": (rect.topRight(), rect.bottomRight(), QPointF(rect.left(), middle.y())),
        }[end]
        return QPolygonF(list(corners))

    def _paint_tiling_lattice(self, painter: QPainter, size: Size, exposed: QRectF) -> None:
        """The tiling lattice's interior lines, over the real image only.

        At `a + k * p` on each tiled axis, `a` the lattice anchor, drawn where
        that falls strictly inside the image. So at the default interval with
        the anchor at the origin there are none: the lattice lines are then
        the image edges, which the extent outline already draws. A moved
        anchor draws its own seam line there, where the dither and gradient
        cells now wrap. With a row shift each row band's vertical segments are
        stepped by `j * shift` from the anchor's column, band `j` starting at
        `ay + j * py` (negative for a band above the anchor row), a brick
        bond, even with the row interval at the image height or the column
        one at its width. An axis whose
        interval is under `LATTICE_MIN_DEVICE_PX` on screen draws nothing,
        and with a shift the vertical segments go with the rows they are cut
        by, whose height decides it too.

        **An axis limited to a run of copies (`Symmetry.counts`) draws no
        lines**, which would promise a repeat across the whole image. With
        one axis limited the shift is already 0, so the other axis draws its
        plain lines; with both limited nothing is drawn.

        Lines are picked from `exposed` grown by the dark pen's reach, since
        a line just outside a repainted region still inks its edge pixel.
        None draw while `lattice_enabled` is off.
        """
        if not self._lattice_enabled:
            return
        symmetry = self._symmetry
        px, py = symmetry.periods(size)
        nx, ny = symmetry.counts(size)
        ax, ay = symmetry.lattice_anchor(size)
        device, device_y = self._device_scales(painter)
        shift = symmetry.row_shift(size)
        rows_shown = py is not None and ny is None and py * device_y >= LATTICE_MIN_DEVICE_PX
        # The first row line below the top edge, which is `py` itself unanchored.
        rows = rows_shown and (ay % py or py) < size.h
        # The `0 < x < w` test below drops edge lines, so a width interval
        # draws nothing without a shift and only the stepped joints with one.
        columns = (
            px is not None
            and nx is None
            and px * device >= LATTICE_MIN_DEVICE_PX
            and (rows_shown or not shift)
        )
        if not (rows or columns):
            return
        image = QRectF(0.0, 0.0, float(size.w), float(size.h))
        reach = 2.0 / max(min(device, device_y), 1e-6)
        area = exposed.adjusted(-reach, -reach, reach, reach).intersected(image)
        if area.isEmpty():
            return
        left, right = math.floor(area.left()), math.ceil(area.right())
        top, bottom = math.floor(area.top()), math.ceil(area.bottom())
        lines = []
        if rows:
            first = -(-(max(top, 1) - ay) // py)
            for k in range(first, (min(bottom, size.h - 1) - ay) // py + 1):
                lines.append(QLineF(left, ay + k * py, right, ay + k * py))
        if columns:
            # Without a shift every band is the same, so one spans the image.
            band, origin = (py, ay) if shift else (size.h, 0)
            for j in range((top - origin) // band, (bottom - 1 - origin) // band + 1):
                y0 = max(origin + j * band, top)
                y1 = min(origin + (j + 1) * band, bottom)
                start = (ax + j * shift) % px
                for k in range(-(-(left - start) // px), (right - start) // px + 1):
                    x = start + k * px
                    if 0 < x < size.w:
                        lines.append(QLineF(x, y0, x, y1))
        painter.save()
        painter.setClipRect(image, Qt.IntersectClip)
        painter.setRenderHint(QPainter.Antialiasing, False)
        for colour, width in (
            (SELECTION_ANT_DARK, 3),
            (SELECTION_ANT_LIGHT, 1),
        ):
            pen = QPen(colour, width)
            pen.setCosmetic(True)
            pen.setCapStyle(Qt.FlatCap)
            painter.setPen(pen)
            painter.drawLines(lines)
        painter.restore()

    def _paint_offset_crosshair(self, painter: QPainter, scale: float) -> None:
        """A two-pen cross at the sprite origin, the same size at every zoom.

        Drawn at the *corner* of the offset pixel rather than its centre: the
        corner is a grid intersection, so at high zoom the mark lands exactly
        on the pixel grid instead of floating half a pixel off it.
        """
        shown = self._shown_offset
        if shown is None:
            return
        reach = OFFSET_CROSSHAIR_REACH / max(scale, 1e-6)
        x, y = float(shown.x), float(shown.y)
        painter.save()
        painter.setRenderHint(QPainter.Antialiasing, False)
        for colour, width in (
            (SELECTION_ANT_DARK, 3),
            (SELECTION_ANT_LIGHT, 1),
        ):
            pen = QPen(colour, width)
            pen.setCosmetic(True)
            painter.setPen(pen)
            painter.drawLine(QPointF(x - reach, y), QPointF(x + reach, y))
            painter.drawLine(QPointF(x, y - reach), QPointF(x, y + reach))
        painter.restore()

    def _paint_check_marks(
        self, painter: QPainter, exposed: QRectF, scale: float, widget=None
    ) -> None:
        """Sprite Check's boxes in the ants' two pens, the same minimum size at
        every zoom, the selected finding's in the palette's highlight."""
        if self._check_marks is None and self._check_mark_current is None:
            return
        boxes, current = self._check_mark_boxes(scale, exposed)
        painter.save()
        painter.setRenderHint(QPainter.Antialiasing, False)
        painter.setBrush(Qt.NoBrush)
        if boxes:
            for colour, width in ((SELECTION_ANT_DARK, 3), (SELECTION_ANT_LIGHT, 1)):
                pen = QPen(colour, width)
                pen.setCosmetic(True)
                painter.setPen(pen)
                painter.drawRects(boxes)
        if current is not None:
            palette = widget.palette() if widget is not None else QApplication.palette()
            for colour, width in (
                (SELECTION_ANT_DARK, CHECK_MARK_CURRENT_PEN_PX),
                (palette.color(QPalette.Highlight), CHECK_MARK_CURRENT_PEN_PX // 2),
            ):
                pen = QPen(colour, width)
                pen.setCosmetic(True)
                painter.setPen(pen)
                painter.drawRect(current)
        painter.restore()

    def _paint_clone_source(self, painter: QPainter, scale: float) -> None:
        """A two-pen ring at the clone source, the same size at every zoom.

        Anchored at the pixel's corner like the offset crosshair, and told apart
        from it by shape alone: the same pen pair keeps it legible on any artwork.
        """
        source = self._clone_source
        if source is None:
            return
        radius = CLONE_SOURCE_RADIUS / max(scale, 1e-6)
        centre = QPointF(float(source.x), float(source.y))
        painter.save()
        painter.setRenderHint(QPainter.Antialiasing, False)
        painter.setBrush(Qt.NoBrush)
        for colour, width in (
            (SELECTION_ANT_DARK, 3),
            (SELECTION_ANT_LIGHT, 1),
        ):
            pen = QPen(colour, width)
            pen.setCosmetic(True)
            painter.setPen(pen)
            painter.drawEllipse(centre, radius, radius)
        painter.restore()

    def _paint_handles(self, painter: QPainter, scale: float) -> None:
        """A tool's in-progress control points and the leash lines between
        them.

        Styled like the clone-source ring above, a marker rather than a
        frame with grips: handles are plain points and lines, not a
        resize/rotate gesture. Sized in device pixels and converted back,
        the same rule every fixed-on-screen mark here follows, so a handle
        stays grabbable at 1600% and does not swallow the image at 1/32.

        A point is a square, or a diamond when it is also a corner; a control
        is a smaller circle, drawn under the points so a handle resting on its
        node leaves the node's own shape readable.
        """
        handles = self._handles
        if handles is None:
            return
        unit = 1.0 / max(scale, 1e-6)
        half = (TRANSFORM_HANDLE_PX / 2.0) * unit
        painter.save()
        painter.setRenderHint(QPainter.Antialiasing, False)
        for (sx, sy), (ex, ey) in handles.leashes:
            for colour, width in (
                (SELECTION_ANT_DARK, 3),
                (SELECTION_ANT_LIGHT, 1),
            ):
                pen = QPen(colour, width)
                pen.setCosmetic(True)
                painter.setPen(pen)
                painter.drawLine(
                    QPointF(float(sx), float(sy)), QPointF(float(ex), float(ey))
                )
        outline = QPen(SELECTION_ANT_DARK, 1)
        outline.setCosmetic(True)
        painter.setPen(outline)
        painter.setBrush(QBrush(SELECTION_ANT_LIGHT))
        radius = half * 0.75
        for cx, cy in handles.controls:
            painter.drawEllipse(QPointF(float(cx), float(cy)), radius, radius)
        # A diamond a device pixel past the square's half side, so its
        # narrower area still reads as a node; well inside `HANDLES_MARGIN`.
        tip = half + unit
        corners = set(handles.corners)
        for px, py in handles.points:
            x, y = float(px), float(py)
            if (px, py) in corners:
                painter.drawPolygon(
                    QPolygonF(
                        [
                            QPointF(x, y - tip),
                            QPointF(x + tip, y),
                            QPointF(x, y + tip),
                            QPointF(x - tip, y),
                        ]
                    )
                )
            else:
                painter.drawRect(QRectF(x - half, y - half, half * 2.0, half * 2.0))
        painter.restore()

    def _paint_text_caret(self, painter: QPainter, scale: float) -> None:
        """The typing caret and the selection wash, on top of everything.

        The caret is one device pixel wide in two passes, dark then light a
        device pixel to its right, so it shows on any artwork as the other
        chrome here does. Only the line blinks and hides without focus
        (`caret_shown`); the selection stays, as a text field's does.
        """
        caret = self._text_caret
        if caret is None:
            return
        painter.save()
        painter.setRenderHint(QPainter.Antialiasing, False)
        painter.setPen(Qt.NoPen)
        painter.setBrush(QBrush(TEXT_SELECTION_COLOUR))
        for x, y, w, h in caret.selection:
            painter.drawRect(QRectF(float(x), float(y), float(w), float(h)))
        if self._caret_shown:
            unit = 1.0 / max(scale, 1e-6)
            top, bottom = float(caret.top), float(caret.top + caret.height)
            for colour, dx in ((SELECTION_ANT_DARK, 0.0), (SELECTION_ANT_LIGHT, unit)):
                pen = QPen(colour, 1)
                pen.setCosmetic(True)
                painter.setPen(pen)
                x = float(caret.x) + dx
                painter.drawLine(QPointF(x, top), QPointF(x, bottom))
        painter.restore()

    def _paint_transform_frame(self, painter: QPainter, scale: float) -> None:
        """The selection-bounds outline: the thing the user grabs to move it.

        **A solid outline where the band underneath is dashed**, and that
        contrast is the whole visual job here: the committed ants are
        suppressed while a frame is up, so without something unbroken in their
        place, picking the tool would read as the selection going inert.

        Drawn as a polygon rather than a rect because the frame is a quad the
        moment rotation exists, and a `QRectF` cannot hold one.

        **The crosshair's pen pair, not the band's**, and the difference is not
        cosmetic. The band gets its second colour from a *dashed* light pen
        letting the dark one show through the gaps, which only works because it
        is dashed: two solid pens of one width would simply overdraw, leaving
        a bare white line that vanishes over pale artwork. So this takes the
        treatment the offset crosshair already uses for chrome that has to stay
        legible over anything: a wide dark pen with a narrow light one on top.
        `TRANSFORM_FRAME_MARGIN` is what pays for the extra reach that costs.
        """
        quad = self._transform_frame
        if quad is None:
            return
        polygon = QPolygonF(
            [QPointF(corner.x, corner.y) for corner in quad.corners]
        )
        painter.save()
        painter.setRenderHint(QPainter.Antialiasing, False)
        painter.setBrush(Qt.NoBrush)
        for colour, width in (
            (SELECTION_ANT_DARK, TRANSFORM_FRAME_PEN_PX),
            (SELECTION_ANT_LIGHT, 1),
        ):
            pen = QPen(colour, width)
            pen.setCosmetic(True)
            painter.setPen(pen)
            painter.drawPolygon(polygon)
        self._paint_transform_handles(painter, quad, scale)
        painter.restore()

    def _paint_transform_handles(self, painter: QPainter, quad, scale: float) -> None:
        """The eight grab targets: four corners and four edge midpoints.

        **Sized in device pixels and converted back**, the crosshair's rule: a
        handle measured in image pixels would be a speck at 1/32 and swallow
        the whole selection at 1600%.

        **And capped through the same `handle_extent` the tool hit-tests
        with**, so what is drawn and what can be grabbed shrink together on a
        small frame. Capping only the hit test would leave the squares drawn at
        full size and overlapping one another while the presses they invite
        went to the interior. See that function for where the cap starts to
        bind, which is smaller than it looks like it should be.

        The geometry comes in from the tool rather than being recomputed here.
        This runs on the hover path, and a frame that recomputed its own corners
        per paint would be doing the tool's arithmetic several times a second
        for a shape that only changes when the tool changes it.
        """
        reach = max(scale, 1e-6)
        half = handle_extent(quad, (TRANSFORM_HANDLE_PX / 2.0) / reach)
        outline = QPen(SELECTION_ANT_DARK, 1)
        outline.setCosmetic(True)
        painter.setPen(outline)
        painter.setBrush(QBrush(SELECTION_ANT_LIGHT))
        for point in tuple(quad.corners) + tuple(quad.edge_midpoints):
            painter.drawRect(
                QRectF(point.x - half, point.y - half, half * 2.0, half * 2.0)
            )

        # The rotation grip, out past the top edge on its stalk. A circle
        # rather than a ninth square, because it does something else entirely:
        # eight identical squares would say there are nine ways to resize.
        spin = rotation_handle(quad, stalk_length(scale))
        top = quad.edge_midpoints[0]
        painter.drawLine(QPointF(top.x, top.y), QPointF(spin.x, spin.y))
        # The grip shrinks with the handles on a small frame; the stalk does
        # not. A short stalk would put the grip back among the corners, and it
        # is the one thing out here that has room to stay where it is.
        grip = handle_extent(quad, (ROTATION_GRIP_PX / 2.0) / reach)
        painter.drawEllipse(
            QRectF(spin.x - grip, spin.y - grip, grip * 2.0, grip * 2.0)
        )
        painter.setBrush(Qt.NoBrush)

    @property
    def _shows_committed_selection(self) -> bool:
        """Whether the ants should draw at all.

        A plain boolean rather than inlined into `_paint_selection`, so the
        decision has a seam a test can assert on directly instead of needing
        to render a frame and count ink of a colour that overlapping content
        could also produce.

        **False while a piece floats with a band beside it**, regardless of
        what `_selection` says. The committed selection still names where the
        piece started; the Move tool keeps `_selection_preview` in sync with
        the piece's current position instead, so drawing both would show two
        outlines disagreeing about where the content is: one that follows and
        one that is stale. A floating block with no band (a Shapes, Line or
        Text preview) has no outline of its own to disagree with, so the ants
        stay: they are the only thing still saying what is selected.

        **False while a transform frame is up**, for the same reason and not
        the same state. There are two such cases and the condition has to cover
        both: the bounds tool holds no floating pixels at all, so gating on the
        block alone would draw the crawling ants at the region's old place and
        the band at its new one; the Move tool raises a frame *and* a block, so
        it is caught either way and the two clauses agree rather than compete.
        Gated on the frame rather than on "any preview exists", which would be
        the tempting generalisation and is wrong: the rect tool's add, subtract
        and intersect modes depend on seeing the committed selection and the
        rubber band at once, since that pairing is how the user aims a combine.

        A Replace gesture explicitly suppresses the old selection, even before
        its first nonempty band. The tool supplies its latched effective mode
        through the preview callback; the canvas never infers it from input.
        """
        return (
            (self._floating is None or self._selection_preview is None)
            and not self._hide_existing_selection
            and self._transform_frame is None
            and self._selection is not None
            and not self._selection.is_empty
        )

    @property
    def _preview_follows_a_floating_piece(self) -> bool:
        """Whether the preview band is currently the Move tool's floating
        piece, rather than an ordinary rubber-band drag.

        Two paint decisions key off this one condition, kept in one place
        rather than as two conditionals that could drift apart:

        - **No wash.** The wash answers "which side of this line is
          selected", which a hairline over arbitrary artwork can only imply,
          but a floating piece answers that question by itself, because
          the pixels the user is placing are the ones that moved. Over a
          floating piece the wash tints the one thing being judged: whether
          the piece sits where the user wants it before they commit.
        - **Animated, not still.** The still band exists to read as
          *provisional*: a drag that has not decided anything yet. A
          floating piece has already decided what it covers; only where it
          sits is still moving. So it gets the same crawling ants a committed
          selection has, tracking the piece instead of a fixed rect, which is
          what Paint.NET's own floating selection does. `_sync_ant_timer`'s
          own condition includes the floating block precisely so the timer is
          actually running by the time this asks for motion.

        Both reported hands-on. A property rather than an inlined
        conditional, the same seam `_shows_committed_selection` is: it makes
        the decision assertable without rendering a frame and measuring ink
        against whatever colours the artwork underneath happens to have.

        **The two decisions above were one property until the Move tool began
        raising its frame before the lift**, and they are now two because they
        stopped having the same answer for the same reason. The wash asks
        "does something else on screen already say which side is selected",
        and a frame over pixels the user is about to carry does; animation asks
        "is what this band covers decided, or still provisional", and before
        the lift nothing has been decided at all. See
        `_preview_marks_pixels_in_hand` for the other half.
        """
        return self._floating is not None

    @property
    def _preview_marks_pixels_in_hand(self) -> bool:
        """Whether the preview band names pixels a tool is carrying, lifted or
        not, and so whether the wash would be tinting the thing being judged.

        Broader than `_preview_follows_a_floating_piece` by exactly one case:
        the Move tool standing ready over a selection, frame up, nothing yet
        cut out of the layer. That case is **indistinguishable from a bounds
        frame at rest** by any state this class holds (both show a band and a
        quad and no floating block), so it arrives as a fact the tool pushes
        rather than as something derived here.

        The bounds tool deliberately does not set it. It carries no pixels, so
        its wash is still the only thing saying which cells inside a bounding
        box a lasso actually selected.
        """
        return self._floating is not None or self._pixels_in_hand

    @property
    def pixels_in_hand(self) -> bool:
        return self._pixels_in_hand

    def set_pixels_in_hand(self, carrying: bool) -> None:
        """The display side of `ToolContext.show_pixels_in_hand`.

        No ant-timer sync, unlike the floating block and the frame: this
        changes whether the band is filled, never whether anything moves.
        """
        carrying = bool(carrying)
        if self._pixels_in_hand == carrying:
            return
        self._pixels_in_hand = carrying
        self.update()

    def _paint_selection(
        self, painter: QPainter, exposed: QRectF, scale: float
    ) -> None:
        """Marching ants for the committed selection, a still band for a drag.

        Both get the same outline and the same wash. What separates them is
        motion alone (the ants crawl and the band does not), which is the
        checkerboard's lesson applied a second time: an overlay is told apart
        from image content by moving differently from it, not by being drawn
        more faintly. Drawn more faintly was the first attempt, and it was
        reported as nearly unnoticeable.
        """
        if self._selection_preview is not None:
            in_hand = self._preview_marks_pixels_in_hand
            self._paint_band(
                painter,
                self._selection_preview,
                shade_alpha=None if in_hand else SELECTION_PREVIEW_SHADE_ALPHA,
                animated=self._preview_follows_a_floating_piece,
                exposed=exposed,
                scale=scale,
            )

        if not self._shows_committed_selection:
            return
        self._paint_band(
            painter,
            self._selection,
            shade_alpha=SELECTION_SHADE_ALPHA,
            animated=True,
            exposed=exposed,
            scale=scale,
        )


class _AltTapGuard(QObject):
    """Stops the menu bar opening for the keyboard when the Alt held for a
    wheel gesture, or pressed mid-drag as the Constrain key, is released.

    Under a style with Alt-key navigation (Fusion is one), the menu bar arms
    on a bare Alt press and disarms on a mouse event or a focus change, never
    on a wheel. It watches through an application event filter, so a mouse
    move sent to this otherwise idle object reaches it. Sent to the viewport
    instead, a buttonless move would end a mirror-knob drag and feed a stroke
    an extra `on_move`.

    Where Alt auto-repeats while held (Windows does), each repeat's shortcut
    override arms the menu bar again, so from the first notch until Alt goes
    up this filters the application's key events and disarms after each
    repeated press, which always follows its override. It never consumes or
    changes an event, and is installed only while a gesture is live.
    """

    def __init__(self, parent: QObject) -> None:
        super().__init__(parent)
        self._live = False

    def notch_taken(self) -> None:
        """An Alt+wheel notch, or an Alt Constrain press mid-drag, was taken:
        disarm now and after each repeat."""
        if not self._live:
            self._live = True
            QCoreApplication.instance().installEventFilter(self)
        self.disarm()

    def disarm(self) -> None:
        move = QMouseEvent(
            QEvent.MouseMove, QPointF(), Qt.NoButton, Qt.NoButton, Qt.NoModifier
        )
        QCoreApplication.sendEvent(self, move)

    def _end(self) -> None:
        self._live = False
        QCoreApplication.instance().removeEventFilter(self)

    def eventFilter(self, watched, event) -> bool:
        kind = event.type()
        if (
            kind in (QEvent.KeyPress, QEvent.KeyRelease, QEvent.ShortcutOverride)
            and event.key() == Qt.Key_Alt
        ):
            if not event.isAutoRepeat():
                # A release ends the gesture; so does a fresh press, should
                # the release have gone to another program.
                self._end()
            elif kind == QEvent.KeyPress:
                self.disarm()
        return False


def _perf_brush_text(tool) -> str | None:
    """`9 round` for the perf trace's drag header, from the tool's public
    options; None for a tool with no Size."""
    options = getattr(tool, "options", None) or {}
    size = options.get("size")
    if size is None:
        return None
    tip = options.get("tip")
    return f"{size} {tip}" if tip else str(size)


# ----------------------------------------------------------------------
# The view
# ----------------------------------------------------------------------


class CanvasWidget(QGraphicsView):
    """The scrollable, zoomable view onto one document."""

    #: (image_x, image_y, inside_image). Emitted on every mouse move.
    cursor_position_changed = pyqtSignal(int, int, bool)
    #: The new scale factor, whenever the ladder moves.
    zoom_changed = pyqtSignal(float)
    #: The new pixel aspect, a `Fraction`, whenever `set_pixel_aspect` moves
    #: it. Not a zoom change: `scale` stays the horizontal scale throughout.
    pixel_aspect_changed = pyqtSignal(object)
    #: A pointer stroke has taken ownership of the canvas, before tool callbacks.
    stroke_started = pyqtSignal()
    #: A tool stroke ended, released or cancelled. The window uses it to
    #: refresh the things a stroke can have changed: the undo labels and the
    #: title's modified marker. Emitted on cancel too, so a cancelled stroke
    #: cannot leave the window showing a history entry that was never recorded.
    stroke_finished = pyqtSignal()
    #: Escape was pressed with no stroke in progress.
    #:
    #: A request rather than an action: clearing a selection is a recorded
    #: document edit, and the canvas has no business pushing history items. It
    #: shows a document; it does not own one.
    deselect_requested = pyqtSignal()
    #: A press or Escape arrived while playback was showing a frame. The
    #: event goes no further, so a click stops playback without painting.
    playback_interrupted = pyqtSignal()
    #: True when an operation preview starts building in the background,
    #: False when it lands, is cancelled, or is cleared.
    preview_rendering_changed = pyqtSignal(bool)
    #: A knob drag moved a mirror line, or Escape put it back: the new
    #: `MirrorAxes` and which line, "x" for the vertical one or "y". Window
    #: state, not document state, so the canvas reports it rather than
    #: keeping it anywhere a document switch would lose it.
    mirror_axes_moved = pyqtSignal(object, str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)

        self._ladder = ZoomLadder()
        #: Display height of an image pixel over its width, under 1 for wide
        #: pixels; each axis scale is `scale` times its `axis_factors` term.
        #: View state only, never saved.
        self._pixel_aspect = PIXEL_ASPECT_SQUARE
        self._compositor: DocumentCompositor | None = None
        self._item = CanvasItem()
        self._item.preview_rendering_changed = self.preview_rendering_changed.emit
        self._scene.addItem(self._item)
        self._footprint_item = FootprintItem()
        self._scene.addItem(self._footprint_item)
        #: One outline per extra copy a press would stamp, grown on demand:
        #: three cover mirroring both ways, tiling can need many more.
        self._footprint_ghosts: list[FootprintItem] = []
        self._footprint_enabled = True
        #: Last hover position in viewport coordinates, or None once the
        #: pointer has left, so an option change can re-place the outline.
        self._hover_pos: QPoint | None = None
        #: Whether the rulers are shown. Declared this early because every
        #: ruler hook reads it, and a resize or palette change can arrive
        #: before the rulers themselves are built further down.
        self._rulers_enabled = False
        #: Which series the rulers count in, a `RULER_STEP_SERIES` key. The
        #: window pushes the stored choice in as it builds.
        self._ruler_steps = "decimal"
        #: The document size the scene rect was last built for, read by
        #: `sync_document_size`. Not `self.image_size`: the compositor's own
        #: buffer only catches up to `document.size` inside `composite()`,
        #: which runs at paint time, so comparing against it here would still
        #: see the pre-crop extent immediately after a resize.
        self._synced_size: Size | None = None

        self._panning = False
        self._pan_origin = QPoint()
        self._pan_button = Qt.NoButton
        #: The Zoom tool's left press, in viewport coordinates, from press to
        #: release, or None. Canvas state rather than tool state: the canvas
        #: performs the gesture (`Tool.view_gesture`).
        self._zoom_origin: QPoint | None = None
        #: The rubber band a Zoom drag shows, built once it passes the drag
        #: distance and removed at release or cancel.
        self._zoom_band: QGraphicsRectItem | None = None
        #: A knob drag in progress, `(axis, start axes, start line, press)`:
        #: the line's half-pixel position and the pointer's scene coordinate
        #: along that axis at the press, or None.
        self._mirror_drag: tuple[str, MirrorAxes, int, float] | None = None

        self._wheel_slots = {
            slot: DEFAULT_WHEEL_BINDINGS[modifier]
            for slot, modifier in _SLOT_MODIFIERS.items()
        }
        self._wheel_bindings = bindings_from_slots(self._wheel_slots)
        #: The Constrain key's stored name and its Qt flag, set by the window.
        self._constrain_slot = "shift"
        self._constrain_modifier = _SLOT_MODIFIERS["shift"]
        #: `(steps) -> bool`, installed by the window; None leaves a tool-size
        #: notch to the parent.
        self._tool_size_handler = None
        #: Keeps an Alt+wheel's Alt from opening the menu bar; dies with the
        #: canvas, and the application drops a deleted filter by itself.
        self._alt_tap_guard = _AltTapGuard(self)

        # QGraphicsView turns drop acceptance on for its viewport as part of
        # its own construction, and nothing here asked for it. Left on, a file
        # dragged over the image area is swallowed and never reaches the
        # window, while no item in the scene accepts drops either, so the
        # drop is silently dead over the one place a user would aim it, and
        # works everywhere else.
        #
        # The *view's* own flag is measured to make no difference either way:
        # its handler ignores a drag no item wants, so the event carries on up
        # regardless. Only the viewport's is load-bearing, so only it is set.
        # `setViewport()` would install a fresh viewport with the flag back
        # on; nothing calls it, and this line has to move with it if that
        # changes.
        self.viewport().setAcceptDrops(False)

        self._tool = None
        self._context_factory = None
        self._stroking = False
        self._stroke_origin = QPoint()
        self._stroke_dragged = False
        #: Which button opened the current stroke, so the move and release
        #: handlers agree with the press about whose drag this is, and so a
        #: secondary-button stroke keeps reporting itself as one for its whole
        #: length rather than only at the press.
        self._stroke_button = Qt.NoButton
        #: The shape the tool last asked for, so a hover neither calls
        #: `setCursor` on every mouse-move nor `unsetCursor`s the pan cursor
        #: out from under a middle-drag. A `Qt.CursorShape`, or
        #: `("icon", name, dpr)` for the badge cursor, since a built `QCursor`
        #: is a fresh object each time and would never compare equal.
        self._tool_cursor = None
        #: The active tool's icon name, pushed in by the window, or None for a
        #: tool with no icon (an addon's).
        self._tool_icon: str | None = None
        self._icon_cursor_enabled = True

        # Started only while there is a selection to animate. See
        # SELECTION_ANT_PERIOD_MS: every tick repaints the whole viewport, so a
        # timer left running is a repaint several times a second on an idle
        # editor.
        self._ant_timer = QTimer(self)
        self._ant_timer.setInterval(SELECTION_ANT_PERIOD_MS)
        self._ant_timer.timeout.connect(self._step_ants)
        self._ant_phase = 0

        # Started only while a stroke with a ticking tool (`Tool.tick_interval_ms`)
        # is held, so a dwell-driven tool keeps painting without the pointer
        # moving. Position and modifiers come from the last press or move
        # event, deliberately not `QCursor.pos()`: reading the real OS cursor
        # errs by 30-43px under synthetic events (measured) and cannot be
        # tested offscreen.
        self._tool_timer = QTimer(self)
        self._tool_timer.timeout.connect(self._step_tool_tick)
        # Runs only while a typing caret is up and the canvas has focus.
        self._caret_timer = QTimer(self)
        self._caret_timer.timeout.connect(self._blink_caret)
        # Every path that can start or end typing announces itself through this.
        self.stroke_finished.connect(self._sync_text_input)
        # A release, a commit or Escape; `_drop_stroke` covers the silent ends.
        self.stroke_finished.connect(self._end_perf_drag)
        # Set while a cancel runs whose caller ends the drag after it (a finish, `cancel_stroke`).
        self._finish_follows = False
        self._tick_x = 0
        self._tick_y = 0
        self._tick_modifiers = 0
        #: The viewport position of that same event, for a modifier key that
        #: changes mid-stroke with the pointer still.
        self._tick_pos = QPoint()

        # Restarted by every composite that builds or uses the split cache.
        self._split_release_timer = QTimer(self)
        self._split_release_timer.setSingleShot(True)
        self._split_release_timer.setInterval(SPLIT_CACHE_IDLE_MS)
        self._split_release_timer.timeout.connect(self._release_split_cache)

        # NoAnchor on both: zoom anchoring is done by explicit scrollbar
        # correction in _zoom_to (measured exact at devicePixelRatio 1 and 2),
        # and resize anchoring is handled in resizeEvent. Qt's AnchorUnderMouse
        # was measured and rejected: it reads the real OS cursor, so it errs
        # by 30-43px under synthetic events and cannot be tested offscreen.
        self.setTransformationAnchor(QGraphicsView.NoAnchor)
        self.setResizeAnchor(QGraphicsView.NoAnchor)

        # Repaint the whole viewport rather than letting Qt blit-and-patch.
        #
        # The default (MinimalViewportUpdate) optimises scrolling by copying the
        # pixels it already has and repainting only the newly exposed strip.
        # That is only sound if every painted thing is phased against the
        # *content*; anything phased against the viewport smears, because the
        # blitted half moves and the repainted half does not. The checkerboard
        # was exactly that bug: a seam on wheel-scroll, and heavy diagonal
        # streaking under a middle-drag pan, which issues many small blits in
        # quick succession.
        #
        # Anchoring the checkerboard to the image origin fixes the cause, and
        # this is the belt to that pair of braces: it makes the whole class of
        # blit artifact unreachable rather than relying on every future painted
        # layer remembering the rule. The cost is small here because paint()
        # draws one already-composited QImage: the compositor still
        # recomposites only its dirty rect, so a full viewport repaint is a
        # blit of our own buffer, not a re-flatten.
        self.setViewportUpdateMode(QGraphicsView.FullViewportUpdate)

        self.apply_theme_colours()
        self.setMouseTracking(True)  # cursor readout without a button held
        self.setFocusPolicy(Qt.StrongFocus)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOn)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOn)
        # Qt's own drag modes are left-button only and would fight the tools
        # (brush, selection and the rest). Panning is handled by hand below.
        self.setDragMode(QGraphicsView.NoDrag)
        self.setFrameShape(QGraphicsView.NoFrame)

        # Children of the view, not of the viewport, so the tool cursor and
        # the canvas's own mouse handling stay off them. Hidden, and taking
        # no room, until `set_rulers_enabled`.
        self._ruler_h = RulerWidget(Qt.Horizontal, self)
        self._ruler_v = RulerWidget(Qt.Vertical, self)
        self._ruler_corner = RulerCorner(self)
        for widget in self._ruler_widgets():
            widget.hide()

        self._apply_scale()

    # ------------------------------------------------------------------
    # Document
    # ------------------------------------------------------------------

    def set_document(self, document: Document | None, *, actual_size: bool = False) -> None:
        """Show `document`, or nothing if None.

        Note what this does *not* do: `scene().clear()`. Clearing deletes the
        C++ objects while Python handles to them survive, and touching one
        afterwards is a segfault rather than an exception. The item is created
        once and lives for the widget's lifetime; only its compositor changes.

        `actual_size` seeds the zoom ladder at `ACTUAL_SIZE_INDEX` instead of
        the largest fitting step. Defaults False rather than reading a
        setting here: this widget stays Qt-adjacent but preference-free, the
        same reason `set_zoom_interpolation` is pushed in rather than read
        from a settings object this class does not hold.
        """
        # A knob drag belongs to the outgoing document's lines: left running,
        # its next move would write them into the incoming document's entry.
        self._mirror_drag = None
        # Before the swap: cancelling afterwards would put the abandoned
        # stroke's pixels back into whichever document is now open.
        self.cancel_stroke()
        # Same reasoning one tier up: a step held for a Redo belongs to the
        # document going out, not to the one coming in.
        self.forget_step_history()
        self._compositor = None if document is None else DocumentCompositor(document)
        self._split_release_timer.stop()
        if self._compositor is not None:
            self._compositor.split_cache_listener = self._split_release_timer.start
            self._compositor.perf_owner = PERF_OWN
        self._item.set_compositor(self._compositor)
        # The overlay belongs to the document that was open, so it goes with
        # it: otherwise the outgoing document's selection is left drawn over
        # the incoming one, at coordinates that need not even be inside it.
        self.set_selection_preview(None)
        self.set_floating_block(None)
        # Cleared here rather than through the window, so the session ends here.
        perf_trace.preview_session_end("preview")
        self.set_preview(None)
        self.set_offset_preview(None)
        self.set_offset_marker(None)
        self.set_clone_source(None)
        self.set_transform_frame(None)
        self.set_text_caret(None)
        self.set_check_marks(())
        self.set_selection(None if document is None else document.selection)
        self._synced_size = None if document is None else document.size
        # Re-placed by the next hover move, against the incoming document.
        self._hide_footprint()

        # Empty bands with nothing open, rather than hidden rulers, so the
        # first image opened does not shift the viewport.
        self._update_rulers()
        if document is None:
            self._scene.setSceneRect(QRectF())
            self.viewport().update()
            return

        if actual_size:
            from daubed.render.viewport import ACTUAL_SIZE_INDEX

            self._ladder.set_index(ACTUAL_SIZE_INDEX)
        else:
            self._ladder.set_index(
                largest_fitting(
                    displayed_size(document.size, self._pixel_aspect),
                    self._viewport_size(),
                )
            )
        self._apply_scale()
        self.center_on_image()
        self.zoom_changed.emit(self.scale)

    @property
    def document(self) -> Document | None:
        return None if self._compositor is None else self._compositor.document

    @property
    def compositor(self) -> DocumentCompositor | None:
        """The live compositor, or None with no document open.

        Exposed read-only so the document strip's thumbnail cache can call
        `composite()` on it without this widget handing over ownership.
        """
        return self._compositor

    @property
    def image_size(self) -> Size:
        return self._item.image_size

    # ------------------------------------------------------------------
    # Selection overlay
    # ------------------------------------------------------------------

    @property
    def selection(self):
        return self._item.selection

    def set_selection(self, selection) -> None:
        """Show a committed selection, with the ants running."""
        self._item.set_selection(selection)
        self._sync_ant_timer()

    @property
    def selection_preview(self):
        return self._item.selection_preview

    def set_selection_preview(self, selection, *, hide_existing: bool = False) -> None:
        """Show a rubber band in progress. `None` clears it.

        Installed on the tool context by the window, so this is what a tool's
        `show_selection_preview` ends up calling, the display side of the
        rule that an uncommitted band is not document state.
        """
        self._item.set_selection_preview(selection, hide_existing=hide_existing)
        self._sync_ant_timer()

    @property
    def floating_block(self):
        return self._item.floating_block

    def set_floating_block(self, block) -> None:
        """Show pixels being moved. `None` clears them.

        The display side of `show_floating_preview`, installed on the tool
        context by the window exactly as the band's is.

        **Also syncs the ant timer.** A piece floats with its own marching
        ants now (see `_paint_selection`), and a fresh Paste with nothing
        selected beforehand leaves `document.selection` at `None` for the
        whole time it floats: `_sync_ant_timer`'s original trigger, driven
        only by the committed selection, would never start the timer for
        that case, and the ants would sit frozen despite asking to crawl.
        """
        self._item.set_floating_block(block)
        self._sync_ant_timer()

    @property
    def offset_marker(self):
        return self._item.offset_marker

    def set_offset_marker(self, point) -> None:
        """Show the document's sprite origin, or None to hide the crosshair."""
        self._item.set_offset_marker(point)

    @property
    def check_marks(self):
        return self._item.check_marks

    def set_check_marks(self, rects, current=None) -> None:
        """Box Sprite Check's findings, `current` highlighted; `()` clears."""
        self._item.set_check_marks(rects, current)

    def centre_on(self, rect) -> None:
        """Scroll so the image `rect` sits mid-view, at the current zoom.

        Through the scene, as the zoom box centres, so it holds under an
        aspect-corrected view."""
        self.centerOn(
            QRectF(float(rect.x), float(rect.y), float(rect.w), float(rect.h)).center()
        )

    @property
    def transform_frame(self):
        return self._item.transform_frame

    def set_transform_frame(self, quad) -> None:
        """Show the selection-bounds handle frame. `None` takes it down.

        **Also syncs the ant timer**, like the floating block and for the
        opposite reason: raising the frame suppresses the committed ants and
        the band that replaces them is deliberately still, so nothing on screen
        is animating and a timer left running would repaint the whole viewport
        several times a second for no visible change.
        """
        self._item.set_transform_frame(quad)
        self._sync_ant_timer()

    @property
    def pixels_in_hand(self) -> bool:
        return self._item.pixels_in_hand

    def set_pixels_in_hand(self, carrying: bool) -> None:
        """Say whether the preview band names pixels a tool is carrying.

        No ant-timer sync here, unlike the floating block and the frame: this
        decides whether the band is *filled*, never whether it moves.
        """
        self._item.set_pixels_in_hand(carrying)

    @property
    def preview(self):
        return self._item.preview

    def set_preview(self, preview) -> None:
        """Show a whole-image operation preview. `None` clears it, and
        returns only once any background build of it has stopped."""
        self._item.set_preview(preview)

    def set_preview_executor(self, executor) -> None:
        """Build previews through `executor` (`ui/preview_worker.py`)."""
        self._item.set_preview_executor(executor)

    @property
    def offset_preview(self):
        return self._item.offset_preview

    def set_offset_preview(self, point) -> None:
        """Show an offset mid-drag. `None` falls back to the document's."""
        self._item.set_offset_preview(point)

    @property
    def clone_source(self):
        return self._item.clone_source

    def set_clone_source(self, point) -> None:
        """Show where a copying tool samples from. `None` hides the ring."""
        self._item.set_clone_source(point)

    @property
    def handles(self):
        return self._item.handles

    def set_handles(self, handles) -> None:
        """A tool's in-progress control points and leash lines, or None to
        take them down. The display side of `ToolContext.show_handles`."""
        self._item.set_handles(handles)

    @property
    def text_caret(self):
        return self._item.text_caret

    def set_text_caret(self, caret) -> None:
        """The typing caret and selection, or None to take them down. The
        display side of `ToolContext.show_text_caret`.

        Each change restarts the blink with the line showing, as a text field
        does, so a caret that just moved is never caught in its dark phase.
        The input method hears of the move too (`updateMicroFocus`): it asks
        `inputMethodQuery` again only when told, so a candidate window would
        otherwise stay where the first key was typed.
        """
        self._item.set_text_caret(caret)
        self._restart_caret_blink()
        if caret is not None and self.hasFocus():
            self.updateMicroFocus()

    def _restart_caret_blink(self) -> None:
        """Show the caret line now if there is one and the canvas has focus,
        and blink it at the desktop's rate from here; hide it otherwise. A
        flash time of 0 or less means a steady caret."""
        shown = self._item.text_caret is not None and self.hasFocus()
        self._item.set_caret_shown(shown)
        flash = QApplication.cursorFlashTime()
        if shown and flash > 0:
            self._caret_timer.start(max(1, flash // 2))
        else:
            self._caret_timer.stop()

    def _blink_caret(self) -> None:
        self._item.set_caret_shown(not self._item.caret_shown and self.hasFocus())

    @property
    def ants_running(self) -> bool:
        return self._ant_timer.isActive()

    @property
    def tick_running(self) -> bool:
        return self._tool_timer.isActive()

    @property
    def shade_colour(self):
        return self._item.shade_colour

    def set_shade_colour(self, colour) -> None:
        """Set the selection wash colour, or None for an outline only."""
        self._item.set_shade_colour(colour)

    def _sync_ant_timer(self) -> None:
        """Whether anything on screen currently wants the ants to crawl.

        Two independent sources, since they are not the same state: the
        committed selection (`_item.selection`) and a floating piece
        (`_item.floating_block`): a Paste with nothing selected beforehand
        has no committed selection at all for as long as it floats, and would
        otherwise leave the ants motionless despite asking to animate.

        The bounds frame subtracts rather than adds: it suppresses the
        committed ants (`_shows_committed_selection`) and puts a *still* band
        in their place, so with a frame up the committed selection is no longer
        a reason to run. Missing that leaves the timer repainting the viewport
        for the whole time the one tool that raises a frame is in use.
        """
        wanted = (
            self._item._shows_committed_selection
            or self._item.floating_block is not None
        )
        if wanted and not self._ant_timer.isActive():
            self._ant_timer.start()
        elif not wanted and self._ant_timer.isActive():
            self._ant_timer.stop()

    def _step_ants(self) -> None:
        # Wraps at twice the dash length, which is the pattern's period: past
        # that the offset repeats, and an ever-growing float offset would
        # eventually lose precision for no benefit.
        self._ant_phase = (self._ant_phase + SELECTION_ANT_STEP) % (
            SELECTION_ANT_DASH * 2
        )
        perf_trace.repaint_cause("ants")
        self._item.set_ant_phase(self._ant_phase)

    def _step_tool_tick(self) -> None:
        """Re-checks its own precondition and self-stops, the way
        `document_strip.py`'s own tick handler does: a defensive backstop
        beside the explicit stop calls at every `_stroking = False` site.

        **A pan in progress suppresses painting without stopping the timer.**
        `mouseMoveEvent` already suppresses `on_move` the same way while
        `_panning` is set, and `mousePressEvent` can start a middle-button pan
        mid-stroke; stopping the timer here would end a spray for the rest of
        the held stroke the moment the pan starts, which reads as a bug.
        Painting resumes on the next tick once `_panning` clears.
        """
        if not self._stroking or self._tool is None:
            self._tool_timer.stop()
            return
        if self._panning:
            return
        context = self.tool_context()
        if context is None:
            self._tool_timer.stop()
            return
        with perf_trace.span("tick"):
            with perf_trace.phase("tool"):
                self._tool.on_tick(context, self._tick_x, self._tick_y, self._tick_modifiers)
            perf_trace.step()

    def invalidate(
        self, rect=None, accounts_for=None, *, inserted=(), removed=(), field_change=None
    ) -> None:
        """Mark part of the document dirty and schedule a repaint.

        `accounts_for` is the tool naming the layer it just wrote to, which is
        what lets the compositor keep the narrow rect instead of recompositing
        the whole document. Positional as well as keyword, because that is the
        shape `ToolContext.invalidate` calls it with. `inserted`/`removed` are
        the compositor's acknowledgement of an invisible list change, and
        `field_change` its acknowledgement of a layer's opacity, blend mode or
        visibility changing.
        """
        if self._compositor is not None:
            perf_trace.repaint_cause("edit")
            # Inside the tool's phase during a stroke, so its own entry there.
            with perf_trace.inner_phase("invalidate"):
                self._compositor.invalidate(
                    rect,
                    accounts_for=accounts_for,
                    inserted=inserted,
                    removed=removed,
                    field_change=field_change,
                )
            self._item.acknowledge_frame_change(rect, accounts_for)
            self._item.update()

    def _release_split_cache(self) -> None:
        if self._compositor is not None:
            self._compositor.release_split_cache()

    def refresh(self) -> None:
        """Repaint without invalidating anything: what is shown depends on
        more than the document's pixels, such as which layer is active."""
        self._item.update()

    # ------------------------------------------------------------------
    # Tools
    # ------------------------------------------------------------------

    def set_tool(self, tool) -> None:
        """Install the tool the left button drives.

        A stroke in progress is cancelled rather than finished by the incoming
        tool, but a *live* tool holding uncommitted content commits instead.
        This is one of the few remaining commits a click cannot substitute
        for: the incoming tool receives every event from here on, so a piece
        left floating would become unreachable rather than merely stale, with
        no history item able to reverse whatever the erase already did.
        """
        self.commit_tool()
        self.cancel_stroke()
        self._cancel_zoom_box()
        if self._panning and self._pan_button == Qt.LeftButton:
            self._end_pan()
        self._tool = tool
        self._sync_text_input()
        self.refresh_tool_footprint()

    @property
    def tool(self):
        return self._tool

    def set_footprint_preview(self, enabled: bool) -> None:
        """Turn the brush footprint outline (and its crosshair pointer) on or off.

        Pushed in rather than read, like `set_zoom_interpolation`: this widget
        holds no settings object.
        """
        self._footprint_enabled = bool(enabled)
        self.refresh_tool_footprint()

    @property
    def footprint_preview(self) -> bool:
        return self._footprint_enabled

    def set_tool_icon(self, name: str | None) -> None:
        """The icon the pointer's badge shows, or None for a tool with none.

        Pushed by the window beside `set_tool`, because which icon a tool has
        is a fact about the tool dock, not about the tool.
        """
        self._tool_icon = name
        self.refresh_tool_footprint()

    def set_tool_icon_cursor(self, enabled: bool) -> None:
        """Turn the tool-icon pointer on or off. Pushed in, like
        `set_footprint_preview`."""
        self._icon_cursor_enabled = bool(enabled)
        self.refresh_tool_footprint()

    @property
    def tool_icon_cursor(self) -> bool:
        return self._icon_cursor_enabled

    def refresh_tool_footprint(self) -> None:
        """Re-ask the tool at the last hover point, without a mouse move.

        For anything that changes the answer while the pointer sits still: a
        size edit, a tool switch, a zoom or a scroll.

        **The cursor readout is re-sent here too**, ahead of the pan and
        mirror-drag exits: a scroll or a zoom moves the image under a pointer
        that has not moved, and the readout would otherwise keep naming the
        pixel that used to be there until the next mouse move.
        """
        if self._hover_pos is not None:
            x, y, inside = self.image_position(self._hover_pos)
            self.cursor_position_changed.emit(x, y, inside)
        if self._hover_pos is None or self._panning or self._mirror_drag is not None:
            self._hide_footprint()
            return
        context = self._with_pointer(self.tool_context(), self._hover_pos)
        x, y, _ = self.image_position(self._hover_pos)
        knob = self._mirror_knob_at(context, self._hover_pos)
        self._apply_tool_cursor(context, x, y, knob)
        self._refresh_footprint(context, x, y, knob)
        self._hover_tool(context, x, y)

    def _hover_tool(self, context, x: int, y: int) -> None:
        """Tell the tool where the pointer is when no stroke is held, so a
        tool whose hover display is its own state (the Clone Stamp's source
        marker) can raise it. A stroke's moves already reach `on_move`."""
        if self._stroking or self._tool is None or context is None:
            return
        self._tool.on_hover(context, x, y)

    def _footprint_mask(self, context):
        """The tool's footprint if the preview should show one, else None."""
        if not self._footprint_enabled or self._tool is None or context is None:
            return None
        return self._tool.footprint(context)

    def _hide_footprint(self) -> None:
        self._footprint_item.hide()
        for ghost in self._footprint_ghosts:
            ghost.hide()

    def _footprint_ghost(self, index: int) -> FootprintItem:
        """The `index`th copy outline, created and added to the scene on first
        use. A new one takes the current scale here: `_apply_scale` only
        rescales outlines that already exist."""
        while len(self._footprint_ghosts) <= index:
            ghost = FootprintItem()
            ghost.set_scale(self._footprint_scale())
            self._scene.addItem(ghost)
            self._footprint_ghosts.append(ghost)
        return self._footprint_ghosts[index]

    def _refresh_footprint(self, context, x: int, y: int, knob: str | None = None) -> None:
        """Show the footprint outline centred on image pixel (x, y) and at each
        mirror and tiling copy, or hide them all: always over a mirror knob
        (`knob`), since a press there moves a line rather than painting.

        The copies come from the hover context's symmetry and document size fed
        through `symmetry_copies` with the footprint's half-side as reach, the
        same call a press there makes, so they cover what the press paints by
        sharing the code rather than by agreeing with it. A tool whose press
        acts once, the Picker's one-pixel sample, says so through
        `Tool.footprint_follows_symmetry`, and only the primary shows.

        **Over `MAX_SYMMETRY_COPIES` only the primary shows**, as a press there
        paints nothing. The press refuses, but nothing guards the hover, and a
        tiny image tiled both ways under a large brush would otherwise build
        over a thousand outlines on one mouse move. Under it, a small tiling
        interval can still make hundreds, so only the `MAX_FOOTPRINT_GHOSTS`
        nearest the pointer show.
        """
        item = self._footprint_item
        mask = None if self._panning or knob is not None else self._footprint_mask(context)
        if mask is None:
            self._hide_footprint()
            return
        h, w = mask.shape
        on_screen = max(h, w) * self._ladder.scale * self.devicePixelRatioF()
        if on_screen < FOOTPRINT_MIN_DEVICE_PX:
            self._hide_footprint()
            return
        item.set_mask(mask)
        item.setPos(float(x - w // 2), float(y - h // 2))
        item.show()

        copies = ()
        symmetry, size = context.symmetry, context.document.size
        if not self._tool.footprint_follows_tiling:
            # A tool that mirrors its press without tiling it: mirror copies only.
            symmetry = dataclasses.replace(
                symmetry, tile_horizontal=False, tile_vertical=False
            )
        if (
            self._tool.footprint_follows_symmetry
            and symmetry.active
            and symmetry.copy_bound(size, w // 2) <= MAX_SYMMETRY_COPIES
        ):
            copies = symmetry_copies(x, y, size, symmetry, w // 2, even=w % 2 == 0)[1:]
        if len(copies) > MAX_FOOTPRINT_GHOSTS:
            copies = sorted(copies, key=lambda c: (c.x - x) ** 2 + (c.y - y) ** 2)
            copies = copies[:MAX_FOOTPRINT_GHOSTS]
        for index, copy in enumerate(copies):
            ghost = self._footprint_ghost(index)
            # `footprint` promises a square, not a symmetric one. The flip plus
            # the parity position is the exact mirror of any mask, odd or even.
            axes = tuple(a for a, flip in ((0, copy.flip_v), (1, copy.flip_h)) if flip)
            ghost.set_mask(np.flip(mask, axes) if axes else mask)
            ghost.setPos(float(copy.x - w // 2), float(copy.y - h // 2))
            ghost.show()
        for ghost in self._footprint_ghosts[len(copies) :]:
            ghost.hide()

    def set_context_factory(self, factory) -> None:
        """Install the callable that builds a `ToolContext` per event.

        Built per event rather than held, because the colour, the active layer
        and even the document can all change between one press and the next,
        and a context captured at install time would be a stale copy of the
        state the tool is supposed to be acting on.
        """
        self._context_factory = factory

    def cancel_stroke(self, *, for_step_back: bool = False) -> bool:
        """Abandon any stroke in progress outright, putting its pixels back.
        Returns whether there was anything to abandon.

        Called on Escape, on a document change, on a History-panel jump, and
        by `step_back_or_cancel` once there is no step left to reverse.
        Merely dropping the stroke would leave its pixels in the document with
        no history item able to reverse them.

        **Outright, in one press, unlike `step_back_or_cancel`, which
        `undo` uses instead.** Escape is the user's explicit "get rid of
        this", and a tool switch's mid-flight interruption needs the incoming
        tool to get every event from here on; neither wants a gentler first
        press that leaves something still floating.

        **`for_step_back` is the one difference between those two callers, and
        it is what makes a discard redoable.** Set, the tool is asked to record
        what a Redo would need before it lets go; clear (Escape, a tool
        switch, a document swap), it is the plain `on_cancel` those have
        always meant, so none of them gains a redoable discard. The branch
        lives here rather than in `step_back_or_cancel` so the `_stroking` and
        `_stroke_button` clearing stays in one place.

        **The guard asks about a live tool as well as about `_stroking`, and
        that is not belt-and-braces.** `mouseReleaseEvent` clears `_stroking`
        *before* calling `on_release`, so the state where a piece is floating
        after a drag is exactly the state where `_stroking` is false: a guard
        reading it alone would return before reaching the tool at precisely the
        moment there is most to lose.

        **`for_step_back` narrows that guard to `tool_has_uncommitted_change`
        rather than `tool_is_live`, and only there.** `step_back_or_cancel`
        is the sole `for_step_back` caller, reached only from Undo once
        `undo_step` has already declined; `MoveBoundsTool` stays live at its
        just-committed identity (see its module docstring), so `tool_is_live`
        alone would fire this on every such Ctrl+Z with nothing to discard,
        eating the press before `document.history.undo()` is ever reached.
        Escape, a tool switch and a document swap keep asking `tool_is_live`
        unchanged: none of those has a "declined already" step ahead of it,
        and clearing an at-rest frame outright on those is not the bug.

        **Those three also reach a tool awaiting input**
        (`tool_is_awaiting_input`, an empty typing placement). No stroke is
        held between keys, so without that clause they would decline and
        leave the placement and its caret behind.

        **The return value is what lets a caller stop after cancelling.** A
        floating piece has no history item, so cancelling it *is* the whole
        answer to a keypress that touches it: the caller needs to know that
        happened so it does not also reach into real document history in the
        same press.
        """
        anything_to_lose = (
            self.tool_has_uncommitted_change
            if for_step_back
            else self.tool_is_live or self.tool_is_awaiting_input
        )
        if not self._stroking and not anything_to_lose:
            return False
        # The trace's drag ends after the tool's cancel work, so that work is on its line.
        finish_follows = self._finish_follows
        self._finish_follows = True
        try:
            self._drop_stroke()
            context = self.tool_context()
            if self._tool is not None and context is not None:
                with perf_trace.phase("tool"):
                    if for_step_back:
                        self._tool.discard_for_step_back(context)
                    else:
                        self._tool.on_cancel(context)
        finally:
            self._finish_follows = finish_follows
            if not finish_follows:
                self._end_perf_drag()
        return True

    def step_back_or_cancel(self) -> bool:
        """What Undo asks, and `cancel_stroke`'s two-press sibling: reverse
        one in-flight step of a live tool's content if there is one,
        otherwise cancel it outright. Returns whether either happened.

        A piece that has been dragged or nudged after landing reverts to
        where it landed on the first press: however much dragging happened,
        it is one gesture and undoing it costs one press, the same rule the
        commit side already keeps. Only once nothing is left to step back
        through does a further press fall through to `cancel_stroke` and
        discard the lift or paste entirely, matching a fresh, unmoved paste's
        own single-press cancel.

        Tried before `cancel_stroke` rather than folded into it, because
        Escape and a tool switch reach `cancel_stroke` too and must not gain
        this method's gentler first press by sharing its logic. The fall-
        through asks for `for_step_back` for the same reason from the other
        side: both of *these* presses are Undo, so both are redoable, and
        neither of theirs is.
        """
        context = self.tool_context()
        if (
            self._tool is not None
            and context is not None
            and self._tool.undo_step(context)
        ):
            self._sync_text_input()
            return True
        return self.cancel_stroke(for_step_back=True)

    def step_forward(self) -> bool:
        """What Redo asks first: put back one step `step_back_or_cancel` took
        away. Returns whether it did anything.

        Named for its sibling rather than `redo`, because it never touches
        `document.history`: a tool's in-flight content has no item there to
        replay. A step that puts typed text back typing takes the keys again
        (`_sync_text_input`), as a press into it would.
        """
        context = self.tool_context()
        if self._tool is None or context is None:
            return False
        stepped = bool(self._tool.redo_step(context))
        if stepped:
            self._sync_text_input()
        return stepped

    def forget_step_history(self) -> None:
        """Tell the tool to drop whatever it is holding for a Redo.

        For the callers that end a line of stepping outright rather than
        continuing it: a document swap, a History-panel jump. **Not a tool
        switch**: nothing changed in the document, and the outgoing tool would
        refuse a stale restore anyway, so it keeps its step for a return.
        """
        if self._tool is not None:
            self._tool.forget_step_history()

    @property
    def stroke_in_progress(self) -> bool:
        """Whether a pointer gesture is held on the canvas right now.

        Not whether the tool is live: this is false straight after a release,
        exactly when a live tool still holds content, so no commit path may
        ask it. It answers only "is a button still down on a stroke", for a
        caller that must not change a tool's options under one.
        """
        return self._stroking

    @property
    def tool_is_live(self) -> bool:
        """Whether the tool is holding content only a commit will land."""
        return self._tool is not None and bool(self._tool.is_live)

    @property
    def tool_is_awaiting_input(self) -> bool:
        """Whether the tool holds a placement with nothing landable yet.

        Never live (see `Tool.is_awaiting_input`), so no commit path asks it;
        a focus loss leaves it alone and every other cancel reaches it.
        """
        return self._tool is not None and bool(self._tool.is_awaiting_input)

    @property
    def tool_wants_text_input(self) -> bool:
        """Whether typed keys go to the tool right now (`Tool.wants_text_input`).

        Read through `getattr`, as `view_gesture` is, so a stand-in tool that
        never types need not declare it.
        """
        return self._tool is not None and bool(getattr(self._tool, "wants_text_input", False))

    @property
    def tool_can_step_back(self) -> bool:
        """Whether `step_back_or_cancel` has a tool step to take that
        `is_live` does not show (`Tool.can_undo_step`), for the Undo item."""
        context = self.tool_context()
        if self._tool is None or context is None:
            return False
        can = getattr(self._tool, "can_undo_step", None)
        return can is not None and bool(can(context))

    @property
    def tool_has_uncommitted_change(self) -> bool:
        """Whether a cancel right now would actually discard something.

        Distinct from `tool_is_live` for exactly one tool today
        (`MoveBoundsTool`, live at rest as well as mid-drag) - see
        `Tool.has_uncommitted_change`.
        """
        return self._tool is not None and bool(self._tool.has_uncommitted_change)

    @property
    def tool_can_step_forward(self) -> bool:
        """Whether `step_forward` would do anything, for the menu to grey on.

        Builds the context the press itself would, so the item and the keypress
        cannot disagree; False with nothing open, which is the state the window
        refreshes its actions in on File > Close.
        """
        context = self.tool_context()
        if self._tool is None or context is None:
            return False
        return bool(self._tool.can_redo_step(context))

    def commit_tool(self) -> None:
        """Land a live tool's outstanding content, if there is any.

        Safe to call unconditionally, which is what every call site needs: a
        tool switch, a focus loss and a Deselect all have to do this and none
        of them knows what the tool is doing.

        **An empty typing placement ends here too** (`end_empty_placement`):
        it holds nothing to land, so every command that settles the tool
        before touching the document (a paste, a layer command, a resize, a
        save) ends it rather than leaving a caret over the result.
        """
        if not self.tool_is_live:
            self.end_empty_placement()
            return
        self._stroking = False
        self._stroke_button = Qt.NoButton
        self._tool_timer.stop()
        context = self.tool_context()
        if context is None:
            return
        self._tool.commit(context)
        self.stroke_finished.emit()

    def end_empty_placement(self) -> bool:
        """End a placement holding nothing landable, silently, and return
        whether there was one. Never a held stroke: that is not a placement.

        What an operation asks before it runs, in place of being refused:
        an empty placement holds nothing, so nothing is lost by ending it,
        and refusing over it would block every menu command behind a click.
        """
        if self._stroking or not self.tool_is_awaiting_input:
            return False
        context = self.tool_context()
        if context is None:
            return False
        self._tool.on_cancel(context)
        self.stroke_finished.emit()
        return True

    def apply_text_edit(self, edit) -> bool:
        """Hand one typed key to the tool as a `tools.text_edit.TextEdit`.
        Returns whether the tool took it.

        `stroke_finished` follows each, as it follows a stroke: an edit can
        make the tool live or not live, and `MainWindow._after_stroke` is
        what refreshes Undo, Finish and Place Text off that.
        """
        context = self.tool_context()
        if self._tool is None or context is None:
            return False
        taken = bool(self._tool.on_text_edit(context, edit))
        if taken:
            self.stroke_finished.emit()
        return taken

    def _sync_text_input(self) -> None:
        """Follow the tool into or out of typing: input methods on while it
        types (and their attribute re-asserted, see `focusInEvent`), focus
        taken so the keys arrive here, and the caret blink restarted."""
        typing = self.tool_wants_text_input
        self.setAttribute(Qt.WA_InputMethodEnabled, typing)
        self.viewport().setAttribute(Qt.WA_InputMethodEnabled, typing)
        if typing and not self.hasFocus():
            self.setFocus(Qt.OtherFocusReason)
        self._restart_caret_blink()

    def _drop_stroke(self) -> None:
        """End the canvas's own record of a stroke, telling the tool nothing."""
        self._stroking = False
        self._stroke_button = Qt.NoButton
        self._tool_timer.stop()
        # A focus loss comes through here with no `stroke_finished`; `cancel_stroke` ends it itself.
        if not self._finish_follows:
            self._end_perf_drag()

    def _cancel_then_finish(self, cancel) -> None:
        """Run `cancel`, then emit `stroke_finished`, leaving the trace's drag
        open until the signal's slots have run, so their work is on its line."""
        self._finish_follows = True
        try:
            cancel()
        finally:
            self._finish_follows = False
        self.stroke_finished.emit()

    def reconnect_perf_drag_end(self) -> None:
        """Move the trace's drag end behind every `stroke_finished` slot
        connected so far, so a listener's post-stroke work lands on the line."""
        self.stroke_finished.disconnect(self._end_perf_drag)
        self.stroke_finished.connect(self._end_perf_drag)

    @staticmethod
    def _end_perf_drag() -> None:
        """Writes the perf trace's drag line, however the stroke ended."""
        perf_trace.end_drag()

    def nudge_tool(self, dx: int, dy: int) -> bool:
        """Ask the tool to shift what it is holding. Returns whether it did.

        **Announces itself, which it did not have to before.** A nudge is a new
        gesture, so it drops any step the tool was holding for a Redo, and
        the Redo item is enabled off exactly that. Without the signal the item
        stays lit over a step the arrow key just threw away, which is the
        menu-entry-that-does-nothing the enablement check exists to prevent.
        """
        context = self.tool_context()
        if self._tool is None or context is None:
            return False
        if not self._tool.nudge(context, dx, dy):
            return False
        self.stroke_finished.emit()
        return True

    def tool_context(self):
        """A freshly built `ToolContext`, or None with nothing open.

        Public because Paste has to hand a block to the Move tool directly:
        it is the one operation that starts a tool's work without a pointer
        event, so it needs the same context an event would have produced
        rather than a second, hand-assembled one that could drift from it.
        """
        return None if self._context_factory is None else self._context_factory()

    # ------------------------------------------------------------------
    # Zoom
    # ------------------------------------------------------------------

    @property
    def scale(self) -> float:
        return self._ladder.scale

    @property
    def zoom_index(self) -> int:
        return self._ladder.index

    def zoom_in(self) -> None:
        self._zoom_to(self._ladder.index + 1, self._viewport_centre())

    def zoom_out(self) -> None:
        self._zoom_to(self._ladder.index - 1, self._viewport_centre())

    def set_zoom_index(self, index: int) -> None:
        """Jump to a ladder step, anchored on the viewport centre.

        Takes an index rather than a scale, because the index is the single
        source of truth for zoom: a control that set a float could put the
        view between two steps, which is the state the ladder exists to make
        unreachable. Clamping is the ladder's, so an out-of-range index from a
        slider that outlived a ladder change lands on an end rather than
        raising.
        """
        self._zoom_to(int(index), self._viewport_centre())

    def zoom_actual(self) -> None:
        from daubed.render.viewport import ACTUAL_SIZE_INDEX

        self._zoom_to(ACTUAL_SIZE_INDEX, self._viewport_centre())

    def zoom_fit(self) -> None:
        """Snap to the largest ladder step at which the image fits.

        Deliberately not an exact fractional fit: an exact fit is almost always
        a fractional scale, and a fractional scale rules the pixel grid
        unevenly. "Fit" means the biggest step that still fits.

        **What fits is what is displayed**, so with tile copies showing it
        is the whole ring, up to three documents across, not the centre copy alone.
        """
        if self._compositor is None:
            return
        with perf_trace.op("zoom"):
            size = self.image_size
            if self._item.ring_shown and not size.is_empty:
                extent = tiled_extent(size, axes=self._item.ring_axes)
                size = Size(extent.w, extent.h)
            moved = self._ladder.set_index(
                largest_fitting(
                    displayed_size(size, self._pixel_aspect), self._viewport_size()
                )
            )
            # Unconditionally, even when the ladder did not move: the viewport may
            # have been resized since, so the overscroll margin can be stale.
            self._apply_scale()
            self.center_on_image()
            if moved:
                self.zoom_changed.emit(self.scale)

    def _zoom_to(self, index: int, anchor: QPoint) -> None:
        """Move to ladder step `index`, keeping the image point under `anchor`
        under `anchor`.

        **The one method both anchoring approaches sit behind.** Manual
        scrollbar correction ships because the step 1 spike measured it exact
        to within half a device pixel at devicePixelRatio 1 and 2 alike, for
        anchor points on the image. Qt's `AnchorUnderMouse` is the fallback if
        the hands-on check disagrees, and swapping is a change to this method
        alone.

        The half-pixel residual is integer-scrollbar quantisation, worst at
        1/8 where one scrollbar unit is eight image pixels. It is inherent to
        scrollbar-based scrolling, not to the correction.
        """
        if self._compositor is None:
            return
        index = ZoomLadder.clamp(index)
        if index == self._ladder.index:
            return

        with perf_trace.op("zoom"):
            before = self.mapToScene(anchor)
            self._ladder.set_index(index)
            self._apply_scale_anchored(anchor, before)
            self.zoom_changed.emit(self.scale)

    @property
    def pixel_aspect(self) -> Fraction:
        """Display height of one image pixel over its width; under 1 is wide.
        1 for square pixels, the chosen shape in the aspect-corrected view."""
        return self._pixel_aspect

    def set_pixel_aspect(self, aspect: Fraction) -> None:
        """Draw every image pixel `aspect` times as tall as it is wide (height
        over width; under 1 is wide), keeping the image point under the
        viewport centre where it is. The zoom stays the pixel's short side.

        A view change only: no pixel, file or history entry moves, and the
        zoom does not change, so `zoom_changed` is not emitted.
        """
        aspect = Fraction(aspect)
        if aspect <= 0:
            raise ValueError(f"pixel aspect must be positive, got {aspect}")
        if aspect == self._pixel_aspect:
            return
        anchor = self._viewport_centre()
        before = self.mapToScene(anchor)
        self._pixel_aspect = aspect
        self._item.set_pixel_aspect(aspect)
        self._apply_scale_anchored(anchor, before)
        self.viewport().update()
        self.pixel_aspect_changed.emit(aspect)

    def _apply_scale_anchored(self, anchor: QPoint, before: QPointF) -> None:
        """`_apply_scale`, then scroll so scene point `before` is back under
        viewport point `anchor`."""
        self._apply_scale()
        # Correct after the scene rect has been resized for the new scale, or
        # the correction is computed against a range that is about to change.
        delta = self.mapFromScene(before) - anchor
        hbar, vbar = self.horizontalScrollBar(), self.verticalScrollBar()
        hbar.setValue(hbar.value() + delta.x())
        vbar.setValue(vbar.value() + delta.y())

    def _apply_scale(self) -> None:
        """Rebuild the view transform and the scene rect from the ladder index
        and the pixel aspect.

        The ladder index is the single source of truth; this is the only place
        a transform is set, so the view can never sit between two steps.
        """
        scale = self._ladder.scale
        fx, fy = axis_factors(self._pixel_aspect)
        self.setTransform(QTransform.fromScale(scale * float(fx), scale * float(fy)))
        self._update_scene_rect()
        for item in (self._footprint_item, *self._footprint_ghosts):
            item.set_scale(self._footprint_scale())
        self.refresh_tool_footprint()
        self._update_rulers()

    def _footprint_scale(self) -> float:
        """The smaller axis scale, so an outline's margin, a device pen width
        in scene units, is big enough along both axes. That is the ladder scale
        for every pixel aspect, since the zoom names the pixel's short side."""
        return self._ladder.scale

    def _update_scene_rect(self) -> None:
        """Integer scene rect: the image plus a viewport-relative overscroll
        margin on every side.

        Both properties matter. **Integer**, because a fractional scene rect
        puts a fractional translation into the view transform, and at 700% that
        makes some pixel cells 7 device pixels wide and some 8, visibly
        uneven ruling. **Viewport-relative** (`ceil(viewport/scale)`) rather
        than a fraction of the image, because a fraction of the image is a
        fractional number of scene units and has the same defect.

        **`self.document.size`, not `self.image_size`.** The latter is the
        compositor's own buffer size, which `composite()` only reallocates at
        paint time; calling this right after a crop or a resize, before the
        next paint has run, would still see the pre-edit extent. The document
        itself is never stale, which is what `sync_document_size` needs this
        to read.

        The ring of tile copies scrolls whole, so the rect is built from
        the tiled extent while that mode is on. Every term stays an integer
        either way, since the extent is a whole number of documents.
        """
        document = self.document
        size = Size(0, 0) if document is None else document.size
        if size.is_empty:
            self._scene.setSceneRect(QRectF())
            return
        extent = (
            tiled_extent(size, axes=self._item.ring_axes) if self._item.ring_shown else None
        )
        left, top = (0, 0) if extent is None else (extent.x, extent.y)
        width, height = (size.w, size.h) if extent is None else (extent.w, extent.h)
        mx, my = overscroll_margin(
            self._viewport_size(), self._ladder.scale, self._pixel_aspect
        )
        self._scene.setSceneRect(
            QRectF(left - mx, top - my, width + 2 * mx, height + 2 * my)
        )

    def center_on_image(self) -> None:
        size = self.image_size
        if not size.is_empty:
            self.centerOn(size.w / 2.0, size.h / 2.0)

    def sync_document_size(self) -> None:
        """Re-fit the scene rect after the document's own size moved under
        this view, and clamp the scroll into whatever range that leaves.

        For a crop, a canvas resize, a resize, a rotate, or an undo of any of
        them: called from `_after_history_change` rather than a
        geometry-only hook, since undo changes the size too and a hook wired
        only into the geometry menu handlers would leave undo showing a
        stale scene rect.

        **Never `set_document`.** That mints a fresh compositor, clears every
        overlay and unconditionally refits and recentres via
        `largest_fitting` and `center_on_image`, which would silently discard
        the user's zoom, scroll and tool-step Redo on every crop or every
        undo of one. This keeps `self._ladder`'s own index untouched and
        reacts only to the part that actually changed: the extent.

        A no-op when the size has not moved, which is most calls: `_apply_scale`
        would otherwise rebuild the same scene rect on every ordinary edit,
        and rebuilding it is also what a scrollbar-range recompute risks
        nudging the scroll position for no reason.

        **`prepareGeometryChange` plus an eager `resize_to_document`, not a
        wait for the next paint.** `CanvasItem.boundingRect()` reads the
        compositor's own buffer size, and that buffer only reallocates lazily
        inside `composite()` otherwise. Left lazy, the item's bounding rect
        would keep reporting the pre-edit size until *something else* forced
        a full repaint (zooming, which rebuilds the view transform
        unconditionally). Until then the crop or resize would sit invisible,
        or worse, Qt's own scene index would go on using a bounding rect the item no
        longer agrees with. `prepareGeometryChange` must be called before
        `boundingRect()` starts returning something different, which is why
        it comes first here, ahead of the resize that makes it different.
        """
        document = self.document
        size = None if document is None else document.size
        if size == self._synced_size:
            return
        self._synced_size = size
        if self._compositor is None:
            return
        self._item.prepareGeometryChange()
        self._compositor.resize_to_document()
        self._apply_scale()
        self._clamp_scroll()

    # ------------------------------------------------------------------
    # Grid
    # ------------------------------------------------------------------

    @property
    def grid_enabled(self) -> bool:
        return self._item.grid_enabled

    def set_grid_enabled(self, enabled: bool) -> None:
        self._item.set_grid_enabled(enabled)

    @property
    def lattice_enabled(self) -> bool:
        return self._item.lattice_enabled

    def set_lattice_enabled(self, enabled: bool) -> None:
        """Show or hide the tiling interval lattice lines. Display only."""
        self._item.set_lattice_enabled(enabled)

    @property
    def tiling_enabled(self) -> bool:
        return self._item.tiling_enabled

    @property
    def ring_axes(self) -> tuple[bool, bool]:
        return self._item.ring_axes

    def set_tiling_enabled(self, enabled: bool) -> None:
        """Show or hide the tile copies the tiling mode lays out.

        **Not a thin proxy, unlike the grid**, because the ring changes the
        scene rect and the fit zoom and nothing an item repaint triggers
        recomputes either. See `_ring_changed` for the refit rule.
        """
        enabled = bool(enabled)
        if self.tiling_enabled == enabled:
            return
        before = self._item.ring_axes
        self._item.set_tiling_enabled(enabled)
        self._ring_changed(before)

    @property
    def ring_override(self) -> tuple[bool, bool] | None:
        return self._item.ring_override

    def set_ring_override(self, axes: tuple[bool, bool] | None) -> None:
        """Show tile copies on `axes` beside whatever View > Tiling shows,
        or stop with None: an effect dialog's Tiled box. Display only, and
        it refits like View > Tiling when the ring grows."""
        before = self._item.ring_axes
        self._item.set_ring_override(axes)
        self._ring_changed(before)

    def _ring_changed(self, before: tuple[bool, bool]) -> None:
        """Rebuild the scene rect and rulers after the ring's axes moved from
        `before`, from the show switch, the tiling mode or an effect dialog's
        override.

        **A ring that grows re-fits**, with a document open: a 128x128 sprite
        fits a 900px viewport at about 6x and its ring needs three times that
        room, so keeping the untiled zoom would leave the copies off screen,
        which reads as the ring being clipped.

        **A ring that shrinks deliberately does not re-fit.** Hiding copies
        should not throw away the zoom you were working at, so it only
        recomputes the scene rect and clamps the scroll into it.
        """
        after = self._item.ring_axes
        if after == before:
            return
        self._update_scene_rect()
        self._update_rulers()
        grew = (after[0] and not before[0]) or (after[1] and not before[1])
        if grew and self._compositor is not None:
            self.zoom_fit()
            return
        self._clamp_scroll()

    def _clamp_scroll(self, h: int | None = None, v: int | None = None) -> None:
        """Pull both scrollbars back into whatever range the scene rect left,
        from their current values or from `h` and `v` where given."""
        hbar, vbar = self.horizontalScrollBar(), self.verticalScrollBar()
        h = hbar.value() if h is None else h
        v = vbar.value() if v is None else v
        hbar.setValue(max(hbar.minimum(), min(h, hbar.maximum())))
        vbar.setValue(max(vbar.minimum(), min(v, vbar.maximum())))

    # ------------------------------------------------------------------
    # Rulers
    # ------------------------------------------------------------------

    @property
    def rulers_enabled(self) -> bool:
        return self._rulers_enabled

    def set_rulers_enabled(self, enabled: bool) -> None:
        """Show or hide the image-pixel rulers along the top and left.

        Shown, they take a ruler's thickness from the viewport's top and left
        through `setViewportMargins`; hidden, the margins go back to zero and
        they cost no space at all. **Neither direction refits or recentres**:
        like hiding the tile copies, the zoom is kept and the scene rect,
        whose overscroll margin is viewport-relative, is rebuilt and the
        scroll clamped into it.
        """
        enabled = bool(enabled)
        if enabled == self._rulers_enabled:
            return
        self._rulers_enabled = enabled
        # Kept by hand: the viewport's resize clamps the scroll against the
        # stale scene rect, before the rebuild below widens the range again.
        scroll = (self.horizontalScrollBar().value(), self.verticalScrollBar().value())
        self._apply_ruler_margins()
        for widget in self._ruler_widgets():
            widget.setVisible(enabled)
        self._update_scene_rect()
        self._clamp_scroll(*scroll)
        self._update_rulers()

    @property
    def ruler_steps(self) -> str:
        return self._ruler_steps

    def set_ruler_steps(self, mode: str) -> None:
        """Count the rulers in `mode`'s series, a `RULER_STEP_SERIES` key.
        Stored while the rulers are hidden, so it shows when they are."""
        if mode not in RULER_STEP_SERIES:
            raise ValueError(f"unknown ruler steps {mode!r}")
        self._ruler_steps = mode
        series = RULER_STEP_SERIES[mode]
        self._ruler_h.set_series(series)
        self._ruler_v.set_series(series)
        self._update_rulers()

    def add_ruler_actions(self, actions) -> None:
        """Offer `actions` from a right-click on either ruler."""
        actions = list(actions)
        for ruler in (self._ruler_h, self._ruler_v):
            ruler.setContextMenuPolicy(Qt.ActionsContextMenu)
            ruler.addActions(actions)

    def _ruler_widgets(self) -> tuple:
        return (self._ruler_h, self._ruler_v, self._ruler_corner)

    def _apply_ruler_margins(self) -> None:
        depth = ruler_thickness(self.font()) if self._rulers_enabled else 0
        self.setViewportMargins(depth, depth, 0, 0)
        self._place_rulers()

    def _place_rulers(self) -> None:
        """Lay the rulers along the viewport's own top and left edges, so the
        horizontal one spans exactly its columns and the vertical one its
        rows: what lets a ruler use the viewport's transform unchanged."""
        if not self._rulers_enabled:
            return
        port = self.viewport().geometry()
        left, top = self.viewportMargins().left(), self.viewportMargins().top()
        self._ruler_h.setGeometry(port.left(), port.top() - top, port.width(), top)
        self._ruler_v.setGeometry(port.left() - left, port.top(), left, port.height())
        self._ruler_corner.setGeometry(port.left() - left, port.top() - top, left, top)

    def _update_rulers(self) -> None:
        """Repaint both rulers, re-reading the hovered pixel: the view moved,
        or what it shows did."""
        if not self._rulers_enabled:
            return
        self._sync_ruler_hover()
        self._ruler_h.update()
        self._ruler_v.update()

    def _sync_ruler_hover(self) -> None:
        if not self._rulers_enabled:
            return
        if self._hover_pos is None or self.document is None:
            x = y = None
        else:
            x, y, _ = self.image_position(self._hover_pos)
        self._ruler_h.set_hover(x)
        self._ruler_v.set_hover(y)

    @property
    def symmetry(self) -> Symmetry:
        return self._item.symmetry

    def set_symmetry(self, symmetry: Symmetry) -> None:
        before = self._item.ring_axes
        self._item.set_symmetry(symmetry)
        self._ring_changed(before)
        # The hover outline's twins move with the toggle, not the next mouse move.
        self.refresh_tool_footprint()

    @property
    def display_remap(self) -> np.ndarray | None:
        return self._item.display_remap

    def set_display_remap(self, remap) -> None:
        """See `CanvasItem.set_display_remap`. `set_document` clears it."""
        self._item.set_display_remap(remap)

    @property
    def frame_view_enabled(self) -> bool:
        return self._item.frame_view_enabled

    def set_frame_view_enabled(self, enabled: bool) -> None:
        self._item.set_frame_view_enabled(enabled)

    @property
    def onion_skin(self) -> OnionSkin:
        return self._item.onion_skin

    def set_onion_skin(self, onion: OnionSkin) -> None:
        self._item.set_onion_skin(onion)

    @property
    def reference(self) -> CanvasReference | None:
        return self._item.reference

    def set_reference(self, reference: CanvasReference | None) -> None:
        """Draw a reference image under or over the document; see
        `CanvasItem._paint_reference`. Paint only: no document call."""
        self._item.set_reference(reference)

    @property
    def displayed_layer(self) -> int | None:
        """The frame playback is showing, or None when it is not running."""
        return self._item.displayed_layer

    def set_displayed_layer(self, index: int | None) -> None:
        self._item.set_displayed_layer(index)

    @property
    def zoom_interpolation(self) -> str:
        return self._item.zoom_interpolation

    def set_zoom_interpolation(self, mode: str) -> None:
        self._item.set_zoom_interpolation(mode)

    @property
    def wheel_bindings(self) -> dict:
        """The slot-keyed wheel bindings in force, as `set_wheel_bindings` took them."""
        return dict(self._wheel_slots)

    def set_wheel_bindings(self, slots) -> None:
        # Rebound rather than updated in place, so no two canvases share a dict.
        self._wheel_slots = {slot: slots[slot] for slot in WHEEL_SLOTS}
        self._wheel_bindings = bindings_from_slots(self._wheel_slots)

    @property
    def constrain_modifier(self) -> str:
        """The Constrain key in force, as a `CONSTRAIN_SLOTS` name."""
        return self._constrain_slot

    def set_constrain_modifier(self, slot: str) -> None:
        if slot not in CONSTRAIN_SLOTS:
            raise ValueError(
                f"unknown constrain key {slot!r}; expected one of {', '.join(CONSTRAIN_SLOTS)}"
            )
        self._constrain_slot = slot
        self._constrain_modifier = _SLOT_MODIFIERS[slot]

    def translate_modifiers(self, modifiers) -> int:
        """`tool_modifiers` under this canvas's Constrain binding."""
        return tool_modifiers(modifiers, self._constrain_modifier)

    def set_tool_size_handler(self, handler) -> None:
        """Install what a `TOOL_SIZE` notch calls: `handler(steps) -> bool`,
        steps being +1 or -1, or None to leave such a notch unhandled.

        Pushed in like the bindings, so the canvas knows nothing about tools'
        options; the result is not read, since a notch is consumed either way.
        """
        self._tool_size_handler = handler

    # ------------------------------------------------------------------
    # Coordinates
    # ------------------------------------------------------------------

    def image_position(self, viewport_pos: QPoint) -> tuple[int, int, bool]:
        """Map a viewport position to integer image coordinates.

        `math.floor`, never `int()`. `int()` truncates toward zero, so it maps
        both -0.5 and +0.5 to 0 and gets every negative coordinate wrong by
        one, and negatives are a real displayed case, since the overscroll
        margin puts genuine scene space outside the image on all four sides.
        """
        scene_pos = self.mapToScene(viewport_pos)
        x = math.floor(scene_pos.x())
        y = math.floor(scene_pos.y())
        size = self.image_size
        inside = 0 <= x < size.w and 0 <= y < size.h
        return x, y, inside

    def scene_position(self, viewport_pos: QPoint) -> PointF:
        """The exact image coordinate under a viewport position, unfloored.

        Beside `image_position` rather than replacing it: whole pixels are what
        the pencil wants and what a tool's `x, y` stay, while a frame tool that
        hit-tests a screen-sized handle needs the fraction those were floored
        from.
        """
        scene_pos = self.mapToScene(viewport_pos)
        return PointF(scene_pos.x(), scene_pos.y())

    def _with_pointer(self, context, viewport_pos: QPoint):
        """`context` carrying the exact pointer, for the event that built it.

        Assigned here because the factory builds a context from window state
        and cannot know where the pointer is. `None` passes through, since a
        context is absent with nothing open.
        """
        if context is not None:
            context.pointer = self.scene_position(viewport_pos)
        return context

    # ------------------------------------------------------------------
    # Mirror line knobs
    # ------------------------------------------------------------------

    def _mirror_knob_at(self, context, viewport_pos: QPoint) -> str | None:
        """The axis of the mirror knob under `viewport_pos` ("x" or "y"), or
        None.

        **A tool handle wins**: the knob takes the pointer only where the
        active tool's `cursor_at` says None or "no-source" (the Clone's
        nothing-to-copy-yet, the one name that is not a handle), so a Move
        frame larger than the image, or a Gradient, Line or Text handle
        dragged out into the margin, still gets its press. The Text tool's
        I-beam counts too: a click in the box being typed into places the
        caret. The Offsets tool
        has no `cursor_at`, so its origin dragged out under a knob loses to
        it; rare, and accepted. None mid-stroke, since a held stroke cannot
        grab a knob and should keep its own pointer and outline.
        """
        if self.document is None or self._stroking:
            return None
        scene = self.mapToScene(viewport_pos)
        for axis, _end, rect in self._item._mirror_knobs(self._ladder.scale):
            if rect.contains(scene):
                break
        else:
            return None
        if self._tool is not None and context is not None:
            x, y, _ = self.image_position(viewport_pos)
            if self._tool.cursor_at(context, x, y) not in (None, "no-source"):
                return None
        return axis

    def _start_mirror_drag(self, axis: str, viewport_pos: QPoint) -> None:
        """Take hold of a line. Its start comes from `lines(document.size)`,
        not the stored value: a line placed at another size reads as centred
        here, and the drag has to start from where it is drawn."""
        size = self.document.size
        axes = self.symmetry.axes
        x2, y2 = axes.lines(size)
        scene = self.mapToScene(viewport_pos)
        press = scene.x() if axis == "x" else scene.y()
        self._mirror_drag = (axis, axes, x2 if axis == "x" else y2, press)
        self._hide_footprint()

    def _drag_mirror_line(self, viewport_pos: QPoint) -> None:
        """Move the held line by the pointer's travel since the press, in half
        pixels, so the press itself does not jump the line to the pointer."""
        document = self.document
        if document is None or self._mirror_drag is None:
            return
        axis, start_axes, start_line, press = self._mirror_drag
        scene = self.mapToScene(viewport_pos)
        travel = (scene.x() if axis == "x" else scene.y()) - press
        # Halves round up, never to even, so every half-pixel step is equally wide.
        moved = start_axes.with_line(
            axis, start_line + math.floor(2.0 * travel + 0.5), document.size
        )
        self._set_mirror_axes(moved, axis)

    def _set_mirror_axes(self, axes: MirrorAxes, axis: str) -> None:
        """Show `axes` and report them, when they differ from what is shown."""
        if axes == self.symmetry.axes:
            return
        self.set_symmetry(dataclasses.replace(self.symmetry, axes=axes))
        self.mirror_axes_moved.emit(axes, axis)

    def _end_mirror_drag(self, *, restore: bool = False) -> None:
        """Let go of the line where it is, or put it back where the drag
        started with `restore`. Nothing was painted, so no `stroke_finished`."""
        drag, self._mirror_drag = self._mirror_drag, None
        if drag is not None and restore:
            self._set_mirror_axes(drag[1], drag[0])
        self.refresh_tool_footprint()

    def _viewport_size(self) -> Size:
        return Size(self.viewport().width(), self.viewport().height())

    def _viewport_centre(self) -> QPoint:
        return QPoint(self.viewport().width() // 2, self.viewport().height() // 2)

    # ------------------------------------------------------------------
    # Events
    # ------------------------------------------------------------------

    def wheelEvent(self, event) -> None:
        self._handle_wheel(event)
        if event.isAccepted() and event.modifiers() & Qt.AltModifier:
            self._alt_tap_guard.notch_taken()

    def _handle_wheel(self, event) -> None:
        vertical = event.angleDelta().y()
        horizontal = event.angleDelta().x()
        modifiers = event.modifiers()
        action = wheel_action(modifiers, self._wheel_bindings)

        if action in (ZOOM, TOOL_SIZE):
            if modifiers & Qt.AltModifier:
                # Qt's xcb plugin delivers an Alt+wheel notch on the other axis.
                notch = horizontal if abs(horizontal) > abs(vertical) else vertical
            else:
                # A horizontal trackpad tilt reports y() == 0. Treating that as
                # a zoom-out (which an earlier prototype did) makes a
                # sideways swipe zoom out, which is baffling in use.
                notch = vertical
            if notch == 0:
                event.ignore()
                return
            steps = 1 if notch > 0 else -1
            if action == ZOOM:
                self._zoom_to(self._ladder.index + steps, event.pos())
            elif self._tool_size_handler is None:
                event.ignore()
                return
            else:
                # Consumed even when nothing changed: an ignored notch would
                # scroll whatever is under the canvas instead.
                self._tool_size_handler(steps)
            event.accept()
            return

        bar = (
            self.verticalScrollBar()
            if action == SCROLL_VERTICAL
            else self.horizontalScrollBar()
        )
        # Fall back to the horizontal delta when there is no vertical one, so a
        # trackpad's sideways swipe scrolls sideways instead of doing nothing.
        delta = vertical if vertical != 0 else horizontal
        if delta == 0:
            event.ignore()
            return
        bar.setValue(bar.value() - delta)
        event.accept()

    def mousePressEvent(self, event) -> None:
        with perf_trace.span("press"):
            self._mouse_press(event)

    def _mouse_press(self, event) -> None:
        if self.displayed_layer is not None:
            # The frame under the pointer is not the one a tool would edit.
            self.playback_interrupted.emit()
            event.accept()
            return
        if self._mirror_drag is not None:
            # Any second button mid knob drag, the middle one included: a pan
            # under a held knob would drag the line along as the view scrolls.
            event.accept()
            return
        if (
            event.button() == Qt.MiddleButton
            and not self._panning
            and self._zoom_origin is None
        ):
            # Manual pan via scrollbar deltas. Qt's ScrollHandDrag is
            # left-button only, and the left button belongs to the tools.
            self._start_pan(event.button(), event.pos())
            event.accept()
            return
        if self._panning or self._zoom_origin is not None:
            # A second button pressed mid-drag is swallowed rather than acted
            # on: starting a tool stroke underneath a pan produces a stroke the
            # user never intended to place.
            event.accept()
            return
        if event.button() == Qt.LeftButton and not self._stroking:
            # Ahead of the tool, which never hears of a press that takes a
            # mirror knob: the knob sits outside the image, where a tool
            # would otherwise start whatever it starts there.
            context = self._with_pointer(self.tool_context(), event.pos())
            axis = self._mirror_knob_at(context, event.pos())
            if axis is not None:
                self._start_mirror_drag(axis, event.pos())
                event.accept()
                return
        if self._view_gesture_press(event):
            return
        if event.button() in (Qt.LeftButton, Qt.RightButton):
            # The right button reaches a tool only if that tool asked for it.
            # It means two unrelated things (rotate what the frame holds, or
            # paint the secondary value), so there is no behaviour to hand
            # the rest, and the four selections still do nothing with it.
            if event.button() == Qt.RightButton and not (
                self._tool is not None and self._tool.wants_secondary_drag
            ):
                super().mousePressEvent(event)
                return
            context = self._with_pointer(self.tool_context(), event.pos())
            if self._tool is not None and context is not None:
                x, y, _ = self.image_position(event.pos())
                self._stroking = True
                self._stroke_button = event.button()
                self._stroke_origin = QPoint(event.pos())
                self._stroke_dragged = False
                modifiers = self._stroke_modifiers(event)
                self._tick_x, self._tick_y, self._tick_modifiers = x, y, modifiers
                self._tick_pos = QPoint(event.pos())
                self.stroke_started.emit()
                if perf_trace.is_enabled():
                    perf_trace.begin_drag(
                        getattr(self._tool, "name", "tool"), _perf_brush_text(self._tool)
                    )
                with perf_trace.phase("tool"):
                    self._tool.on_press(context, x, y, modifiers)
                self._sync_text_input()
                if self._tool.tick_interval_ms > 0:
                    self._tool_timer.setInterval(self._tool.tick_interval_ms)
                    self._tool_timer.start()
                event.accept()
                return
        super().mousePressEvent(event)

    def _note_travel(self, pos: QPoint) -> None:
        if self._stroking and not self._stroke_dragged:
            self._stroke_dragged = (
                pos - self._stroke_origin
            ).manhattanLength() >= QApplication.startDragDistance()

    def _stroke_modifiers(self, event) -> int:
        """Qt's modifiers, plus the stroke's button and latched screen travel.

        Read from `_stroke_button` rather than from the event, because a move
        event carries the buttons *held*, not the one that opened the stroke,
        and a release carries the one let go. Taking it from the stroke's own
        record is what keeps a secondary drag reporting itself as one from
        press to release. Dragged also comes from that record, so returning
        to the press point cannot turn a drag back into a click.
        """
        flags = tool_modifiers(event.modifiers(), self._constrain_modifier)
        if self._stroke_button == Qt.RightButton:
            flags |= MOD_SECONDARY
        if self._stroke_dragged:
            flags |= MOD_DRAGGED
        return flags

    def mouseMoveEvent(self, event) -> None:
        with perf_trace.span("move"):
            self._mouse_move(event)

    def _mouse_move(self, event) -> None:
        if self._panning:
            delta = event.pos() - self._pan_origin
            self._pan_origin = event.pos()
            hbar, vbar = self.horizontalScrollBar(), self.verticalScrollBar()
            hbar.setValue(hbar.value() - delta.x())
            vbar.setValue(vbar.value() - delta.y())

        x, y, inside = self.image_position(event.pos())
        self.cursor_position_changed.emit(x, y, inside)

        if self._mirror_drag is not None and not event.buttons() & Qt.LeftButton:
            # The release went somewhere else (a dialog, another window), so
            # the drag ends where it is rather than following a bare hover.
            self._end_mirror_drag()
        dragging = self._mirror_drag is not None
        context = (
            None
            if self._panning or dragging
            else self._with_pointer(self.tool_context(), event.pos())
        )
        if dragging:
            self._drag_mirror_line(event.pos())
        if self._zoom_origin is not None:
            if event.buttons() & Qt.LeftButton:
                self._grow_zoom_box(event.pos())
            else:
                # The release went elsewhere: drop the box, as a knob drag does.
                self._cancel_zoom_box()
        if self._stroking and not event.buttons() & self._stroke_button:
            # The release went elsewhere while a live tool kept its stroke
            # through a focus loss: it ends here, not on a bare hover's moves.
            self._release_stroke(event)
        if self._stroking:
            perf_trace.note_move()
        if self._stroking and not self._panning:
            if self._tool is not None and context is not None:
                self._note_travel(event.pos())
                modifiers = self._stroke_modifiers(event)
                self._tick_x, self._tick_y, self._tick_modifiers = x, y, modifiers
                self._tick_pos = QPoint(event.pos())
                with perf_trace.phase("tool"):
                    self._tool.on_move(context, x, y, modifiers)
                perf_trace.step()
        # Recorded mid-pan too, so a refresh after the release uses where the
        # pointer actually is; `_refresh_footprint` hides it while panning.
        self._hover_pos = QPoint(event.pos())
        self._sync_ruler_hover()
        if not self._panning and not dragging:
            knob = self._mirror_knob_at(context, event.pos())
            self._apply_tool_cursor(context, x, y, knob)
            self._refresh_footprint(context, x, y, knob)
            self._hover_tool(context, x, y)

        # super() unconditionally, and never returned-around above. An
        # earlier prototype returned early from its pan branch, which
        # starves QGraphicsView of the move events it needs to keep its own
        # state current.
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        with perf_trace.span("release"):
            self._mouse_release(event)

    def _mouse_release(self, event) -> None:
        if self._panning and event.button() == self._pan_button:
            self._hover_pos = QPoint(event.pos())
            self._end_pan()
            if event.button() == Qt.LeftButton:
                # The Pan tool's open hand comes straight back, not on the next move.
                self.refresh_tool_footprint()
            event.accept()
            return
        if self._zoom_origin is not None and event.button() == Qt.LeftButton:
            self._finish_zoom_box(event.pos())
            event.accept()
            return
        if self._mirror_drag is not None:
            if event.button() == Qt.LeftButton:
                self._hover_pos = QPoint(event.pos())
                self._end_mirror_drag()
            event.accept()
            return
        if self._stroking and event.button() == self._stroke_button:
            self._release_stroke(event)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def _release_stroke(self, event) -> None:
        """End the held stroke at `event`'s position, as its release."""
        self._note_travel(event.pos())
        self._stroking = False
        self._tool_timer.stop()
        context = self._with_pointer(self.tool_context(), event.pos())
        if self._tool is not None and context is not None:
            x, y, _ = self.image_position(event.pos())
            with perf_trace.phase("tool"):
                self._tool.on_release(context, x, y, self._stroke_modifiers(event))
        self._stroke_button = Qt.NoButton
        self.stroke_finished.emit()

    def mouseDoubleClickEvent(self, event) -> None:
        """Offered to the tool first (the Text tool types into placed text or
        selects a word on it), else `QGraphicsView`'s own handling as before.

        Leaves `_stroking` alone: the first click's press and release have
        already opened and closed the stroke, and the release still to come
        finds no stroke to end.
        """
        if self.displayed_layer is not None:
            self.playback_interrupted.emit()
            event.accept()
            return
        if self._panning or self._mirror_drag is not None:
            event.accept()
            return
        if getattr(self._tool, "view_gesture", None) is not None:
            # Qt sends a quick second press as a double-click; under Pan and
            # Zoom it is just another press, or every second click is lost.
            self.mousePressEvent(event)
            return
        if event.button() == Qt.LeftButton and self._tool is not None:
            context = self._with_pointer(self.tool_context(), event.pos())
            if self._mirror_knob_at(context, event.pos()) is not None:
                # The second click on a knob is not the tool's either.
                event.accept()
                return
            if context is not None:
                x, y, _ = self.image_position(event.pos())
                modifiers = tool_modifiers(event.modifiers(), self._constrain_modifier)
                if self._tool.on_double_click(context, x, y, modifiers):
                    self._sync_text_input()
                    event.accept()
                    return
        super().mouseDoubleClickEvent(event)

    def focusOutEvent(self, event) -> None:
        """An alt-tab mid-stroke must not leave half a stroke recorded.

        Not `leaveEvent`: the cursor leaving the widget during a drag is
        ordinary (it is how you draw to the very edge), and Qt keeps
        delivering moves to the widget that owns the grab. Losing focus is the
        case where the next event may never arrive at all.

        **A live tool is left alone here, neither committed nor cancelled.**
        The Paint.NET convention this is modelled on resolves a floating piece
        only on an explicit action (Ctrl+D, Enter, a tool switch, a document
        swap), and losing window focus is not one of those; the piece has
        nothing to lose by sitting untouched until the user comes back to it,
        unlike an ordinary stroke, which genuinely has no next event coming
        and must be cancelled so it cannot sit half-finished.

        **A tool awaiting input is left alone too** (an empty typing
        placement): clicking Bold or the Size box before the first key takes
        the focus, and must not end the placement the key is meant for. Only
        the canvas's stroke flag ends: a release that never arrives must not
        feed later moves to the tool as a drag nobody is making.

        **A live tool's stroke stays open, but its tick stops**: a mode that
        works while the button is held (a Liquify twirl) must not keep working
        behind another window. If the release then never arrives, the first
        move with the button up ends the stroke (`mouseMoveEvent`).

        The caret line hides while the canvas has no focus, as a text field's
        does: keys typed now would not reach it.
        """
        # A knob drag ends where it is: unlike a stroke it has nothing to lose.
        self._mirror_drag = None
        self._cancel_zoom_box()
        # The release may never arrive, and a pan left on scrolls on bare hover.
        self._end_pan()
        if self.tool_is_awaiting_input:
            self._drop_stroke()
        elif not self.tool_is_live:
            self.cancel_stroke()
        else:
            self._tool_timer.stop()
        super().focusOutEvent(event)
        self._restart_caret_blink()

    def focusInEvent(self, event) -> None:
        """The caret comes back with the focus. **Input methods are
        re-asserted after `super()`**, because `QGraphicsView` resets
        `WA_InputMethodEnabled` from its scene's focus item on the way in, and
        this view's scene has none: typing would lose its input method on
        every return from another widget."""
        super().focusInEvent(event)
        if self.tool_wants_text_input:
            self.setAttribute(Qt.WA_InputMethodEnabled, True)
            self.viewport().setAttribute(Qt.WA_InputMethodEnabled, True)
        self._restart_caret_blink()

    def event(self, event) -> bool:
        """Claim the typing keys ahead of the shortcuts, and keep Tab.

        **At `ShortcutOverride`**, the step Qt runs before matching any
        shortcut: accepting it delivers the key to `keyPressEvent` instead,
        exactly as a text field claims its keys. Only while the tool types
        (`tool_wants_text_input`), and only keys `_text_edit_for` turns into
        an edit, so Ctrl+Z, Ctrl+Return (Place Text) and every other
        shortcut still reach their actions.

        **Tab and Backtab are swallowed on `KeyPress`**, before
        `QWidget::event` turns them into a focus move, which it does ahead of
        `keyPressEvent`; claiming them at the override would not keep focus.
        They type nothing.
        """
        kind = event.type()
        if kind == QEvent.ShortcutOverride and self.tool_wants_text_input:
            if self._text_edit_for(event, peek=True) is not None:
                event.accept()
                return True
        elif (
            kind == QEvent.KeyPress
            and event.key() in (Qt.Key_Tab, Qt.Key_Backtab)
            and self.tool_wants_text_input
        ):
            event.accept()
            return True
        return super().event(event)

    def _text_edit_for(self, event, *, peek: bool = False):
        """The `TextEdit` a key means while typing, or None for a key that is
        not an editing key (a shortcut, Escape, a function key).

        Standard sequences through `QKeyEvent.matches`, so each platform's own
        word, line and clipboard keys work without this reading modifiers.
        Printable text types with no Ctrl, Alt or Meta held, **or with both
        Ctrl and Alt**: AltGr arrives that way on Windows, and AltGr+Z on a
        Polish layout must type a letter, not reach Undo Across Images.
        `peek` skips reading the clipboard, for the override's yes or no.
        """
        for standard, edit in _TEXT_EDIT_KEYS:
            if event.matches(standard):
                return edit
        if event.matches(QKeySequence.Paste):
            text = "" if peek else QApplication.clipboard().text()
            # An image-only clipboard types nothing, and the key stays claimed.
            return text_edit.TextEdit(text_edit.INSERT, text=text, paste=True)
        mods = event.modifiers()
        ctrl, alt = bool(mods & Qt.ControlModifier), bool(mods & Qt.AltModifier)
        bare = not (ctrl or alt or mods & Qt.MetaModifier)
        key = event.key()
        if key == Qt.Key_Backspace and not (ctrl or alt):
            return text_edit.TextEdit(text_edit.BACKSPACE)
        if key in (Qt.Key_Return, Qt.Key_Enter) and bare:
            return text_edit.TextEdit(text_edit.INSERT, text="\n")
        text = event.text()
        if text and text.isprintable() and (bare or (ctrl and alt)):
            return text_edit.TextEdit(text_edit.INSERT, text=text)
        return None

    def inputMethodEvent(self, event) -> None:
        """An input method's committed text types as keys do. Preedit (the
        composition still being chosen) is not drawn inline."""
        if self.tool_wants_text_input:
            if event.commitString():
                self.apply_text_edit(
                    text_edit.TextEdit(text_edit.INSERT, text=event.commitString())
                )
            event.accept()
            return
        super().inputMethodEvent(event)

    def inputMethodQuery(self, query):
        """Where the caret is, in this widget's coordinates, so an input
        method's candidate window opens beside it."""
        caret = self._item.text_caret
        if query == Qt.ImCursorRectangle and self.tool_wants_text_input and caret is not None:
            return self.text_caret_widget_rect()
        if query == Qt.ImEnabled:
            return self.tool_wants_text_input
        return super().inputMethodQuery(query)

    def text_caret_widget_rect(self) -> QRect | None:
        """The caret line on screen, in this widget's coordinates, or None
        with no caret up. Mapped through the view, then by the viewport's
        offset inside the widget (rulers sit beside it)."""
        caret = self._item.text_caret
        if caret is None:
            return None
        line = QRectF(float(caret.x), float(caret.top), 0.0, float(caret.height))
        shown = self.mapFromScene(line).boundingRect()
        return shown.translated(self.viewport().pos())

    def cancel_on_escape(self) -> bool:
        """Escape's half that never edits the document: put a dragged mirror
        line back, stop playback, stop typing (keeping typed text, placed),
        or cancel a stroke or a pending tool. Returns whether it did any of
        them. So typed text takes two Escapes to discard, and an empty
        placement one, from the canvas and from the window alike.

        Shared by the canvas's own Escape, which deselects when this returns
        False, and by `MainWindow.keyPressEvent`, which receives an Escape
        every other widget declined and must never deselect on its behalf.
        """
        if self._mirror_drag is not None:
            # First, so the press that abandons a knob drag deselects nothing.
            self._end_mirror_drag(restore=True)
            return True
        if self._zoom_origin is not None:
            # A zoom box abandoned mid-drag leaves the zoom where it was.
            self._cancel_zoom_box()
            return True
        if self.displayed_layer is not None:
            # One thing per press: stopping playback, not also a deselect.
            self.playback_interrupted.emit()
            return True
        if self._stop_typing():
            # Typed text is kept, placed: one Escape never throws a paragraph
            # away, a drag-select or handle drag held at the time included.
            self._cancel_then_finish(self._drop_stroke)
            return True
        if self._stroking or self.tool_is_live or self.tool_is_awaiting_input:
            # A live tool cancels rather than commits: Escape is the user's
            # explicit "get rid of this", the one gesture in this model that
            # is not about landing the piece.
            self._cancel_then_finish(self.cancel_stroke)
            return True
        return False

    def _stop_typing(self) -> bool:
        """Escape's first step on typed text (`Tool.stop_typing`)."""
        if not self.tool_wants_text_input:
            return False
        context = self.tool_context()
        if context is None or not self._tool.stop_typing(context):
            return False
        self._sync_text_input()
        return True

    def keyPressEvent(self, event) -> None:
        """Typing, Escape and the arrow keys, handled by the canvas itself.

        **Not command-registry commands.** These are canvas key handling in
        the same override that has always caught `Escape`, not `QAction`s
        with bindable sequences, so they carry no registry row and cannot
        clash with one. The arrows only do anything while a tool answers a
        nudge, and fall through to the view otherwise, so they cost nothing
        the rest of the time. **The typing keys are the same kind**: local
        editing keys, as a text field's are, claimed in `event` only while
        the tool types, so they too carry no registry rows.

        **Enter used to be handled here too, and no longer is.** It is a real
        `QAction` now (`edit-commit`), so it can appear in the Edit menu, the
        keybind editor, and be rebound, the AGENTS.md hard rule this
        function's own docstring used to carve an exception out of. While
        typing, Return types a new line instead, claimed like any other
        typing key, and placing is `edit-place-text` (Ctrl+Return).
        """
        if self.tool_wants_text_input:
            edit = self._text_edit_for(event)
            if edit is not None:
                self.apply_text_edit(edit)
                event.accept()
                return
        key = event.key()
        if key == Qt.Key_Escape:
            # Two different operations behind one key, and the order is the
            # whole point: mid-stroke, Escape abandons the stroke and leaves
            # any committed selection alone; with no stroke running there is
            # nothing to abandon, so it means "deselect". Merging them would
            # make an interrupted drag throw away the previous selection too.
            if not self.cancel_on_escape():
                self.deselect_requested.emit()
            event.accept()
            return

        step = _ARROW_STEPS.get(key)
        if step is not None:
            multiplier = (
                ARROW_FAST_MULTIPLIER
                if event.modifiers() & Qt.ControlModifier
                else 1
            )
            if self.nudge_tool(step[0] * multiplier, step[1] * multiplier):
                event.accept()
                return

        self._modifier_key_changed(event, pressed=True)
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event) -> None:
        self._modifier_key_changed(event, pressed=False)
        super().keyReleaseEvent(event)

    def _modifier_key_changed(self, event, *, pressed: bool) -> None:
        """Re-dispatch a stroke whose keyboard modifiers changed with the
        pointer still, so the Constrain key works pressed or let go mid-drag.

        The key's own flag is set from whether it went down or up rather than
        read from `event.modifiers()`, which on X11 reports the state from
        before a modifier's own press. Letting go of one of two held Shift
        keys therefore reads as released until the next pointer move.
        """
        qt_flag = _MODIFIER_KEYS.get(event.key())
        if qt_flag is None or event.isAutoRepeat() or not self._stroking or self._panning:
            return
        held = int(event.modifiers())
        held = held | int(qt_flag) if pressed else held & ~int(qt_flag)
        flags = tool_modifiers(held, self._constrain_modifier)
        flags |= self._tick_modifiers & (MOD_SECONDARY | MOD_DRAGGED)
        if pressed and int(qt_flag) == self._constrain_modifier == int(Qt.AltModifier):
            # A bare Alt tap arms the menu bar, whose focus grab would cancel the drag.
            self._alt_tap_guard.notch_taken()
        if flags == self._tick_modifiers:
            return
        self._tick_modifiers = flags
        context = self._with_pointer(self.tool_context(), self._tick_pos)
        if self._tool is not None and context is not None:
            self._tool.on_modifiers_changed(context, self._tick_x, self._tick_y, flags)

    def leaveEvent(self, event) -> None:
        self._pointer_left()
        super().leaveEvent(event)

    def viewportEvent(self, event) -> bool:
        # The view's own `leaveEvent` only fires once the pointer leaves the
        # whole view, so moving off the viewport onto a ruler or a scrollbar
        # would leave the outline, the hover marker and the readout behind.
        if event.type() == QEvent.Leave:
            self._pointer_left()
        return super().viewportEvent(event)

    def _pointer_left(self) -> None:
        # Defensive: a drag that ends outside the widget never delivers a
        # release here, and a pan stuck on would grab every later mouse move.
        self._end_pan()
        self._hover_pos = None
        self._hide_footprint()
        self._sync_ruler_hover()
        self.cursor_position_changed.emit(0, 0, False)

    def paintEvent(self, event) -> None:
        with perf_trace.viewport_paint():
            super().paintEvent(event)

    def scrollContentsBy(self, dx: int, dy: int) -> None:
        perf_trace.repaint_cause("scroll")
        # A scroll moves the image under a pointer that has not moved.
        super().scrollContentsBy(dx, dy)
        self.refresh_tool_footprint()
        self._update_rulers()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        # The overscroll margin is defined in viewport terms, so a window
        # resize changes it. Without this the margin is stale and the image
        # drifts against the scrollbars as the window changes size.
        self._update_scene_rect()
        self._place_rulers()
        self._update_rulers()

    def changeEvent(self, event) -> None:
        super().changeEvent(event)
        if event.type() == QEvent.PaletteChange:
            self.apply_theme_colours()
            self.viewport().update()
            self._update_rulers()
        elif event.type() == QEvent.FontChange and self._rulers_enabled:
            # A theme can change the font, and the ruler's depth follows it.
            self._apply_ruler_margins()
            self._update_scene_rect()
            self._update_rulers()

    def apply_theme_colours(self) -> None:
        """Set the backdrop brush from the active theme. Idempotent: compare
        before setting, called from both `__init__` and a live theme switch.

        The grid pen, extent-outline pen and checkerboard tile all read
        `themes.active()` fresh on every paint already, so they need no
        equivalent push here; this is the one canvas colour Qt caches as a
        brush on the view rather than re-fetching per paint.
        """
        backdrop = themes.active().canvas.backdrop
        if self.backgroundBrush().color() != backdrop:
            self.setBackgroundBrush(QBrush(backdrop))

    def _apply_tool_cursor(self, context, x: int, y: int, knob: str | None = None) -> None:
        """Show whatever the tool says the pointer means here.

        **Tracks what it last set rather than pushing every move.** A bare
        `setCursor`/`unsetCursor` pair per mouse-move would be a Qt call per
        event on the hover path, and worse, an unconditional `unsetCursor`
        would take the closed-hand pan cursor away the instant a pan produced
        its first move. Nothing is touched unless the answer actually changed.

        First match wins: `cursor_at`'s answer when it names a handle, then a
        mirror knob (`knob`, which `_mirror_knob_at` already gave up to any
        handle), then `cursor_at`'s other answer (a tool saying why nothing
        will happen), then the tool's icon as a badge beside a crosshair,
        then a plain crosshair for a tool with a footprint while the outline
        preview is on, then the ordinary pointer. The badge already carries a
        crosshair at its hotspot, so the outline centres on it.
        """
        name = None
        live = self._tool is not None and context is not None
        if live and knob is None:
            name = self._tool.cursor_at(context, x, y)
        shape = MIRROR_KNOB_CURSORS[knob] if knob is not None else None
        if shape is None and name:
            shape = TOOL_CURSORS.get(name)
        if shape is None and live and self._icon_cursor_enabled and self._tool_icon:
            shape = ("icon", self._tool_icon, self.devicePixelRatioF())
        if shape is None and self._footprint_mask(context) is not None:
            shape = Qt.CrossCursor
        if shape == self._tool_cursor:
            return
        self._tool_cursor = shape
        # On the viewport, not the view: the view's scroll bars would inherit it.
        viewport = self.viewport()
        if shape is None:
            viewport.unsetCursor()
        elif isinstance(shape, tuple):
            _, icon_name, dpr = shape
            viewport.setCursor(tool_cursor(icon_name, dpr))
        else:
            viewport.setCursor(shape)

    def _start_pan(self, button, pos: QPoint) -> None:
        """Begin a pan held by `button`: middle-drag from any tool, or the
        left button under the Pan tool. Release, focus loss and the
        second-button swallow all key off `_pan_button`."""
        self._panning = True
        self._pan_button = button
        self._pan_origin = QPoint(pos)
        self.viewport().setCursor(Qt.ClosedHandCursor)
        self._hide_footprint()

    def _view_gesture_press(self, event) -> bool:
        """Run the Pan or Zoom tool's press, returning whether it took it.

        Ahead of the tool dispatch, so the right button reaches the Zoom
        tool without `wants_secondary_drag`, and after the mirror knob check,
        so a knob still wins under either tool.
        """
        gesture = getattr(self._tool, "view_gesture", None)
        if gesture is None or self._stroking or self._compositor is None:
            return False
        button = event.button()
        if gesture == "pan":
            if button != Qt.LeftButton:
                return False
            self._start_pan(button, event.pos())
        elif gesture == "zoom":
            if button == Qt.RightButton:
                self._zoom_to(self._ladder.index - 1, event.pos())
            elif button == Qt.LeftButton:
                self._zoom_origin = QPoint(event.pos())
            else:
                return False
        else:
            return False
        event.accept()
        return True

    def _zoom_box_rect(self, pos: QPoint) -> QRectF:
        """The scene (image pixel) rect between the Zoom press and `pos`."""
        return QRectF(
            self.mapToScene(self._zoom_origin), self.mapToScene(pos)
        ).normalized()

    def _grow_zoom_box(self, pos: QPoint) -> None:
        if self._zoom_band is None:
            travel = (pos - self._zoom_origin).manhattanLength()
            if travel < QApplication.startDragDistance():
                return
            band = QGraphicsRectItem()
            pen = QPen(self.palette().color(QPalette.Highlight))
            pen.setCosmetic(True)
            pen.setWidth(1)
            band.setPen(pen)
            band.setBrush(QBrush(Qt.NoBrush))
            band.setZValue(3.0)
            band.setAcceptedMouseButtons(Qt.NoButton)
            self._scene.addItem(band)
            self._zoom_band = band
        self._zoom_band.setRect(self._zoom_box_rect(pos))

    def _finish_zoom_box(self, pos: QPoint) -> None:
        """A click zooms in one step at `pos`; a box zooms to fit it.

        A box under one image pixel on either side counts as a click, so a
        shaky click at a high zoom still zooms rather than doing nothing.
        """
        dragged = self._zoom_band is not None
        rect = self._zoom_box_rect(pos)
        self._cancel_zoom_box()
        if not dragged or rect.width() < 1.0 or rect.height() < 1.0:
            self._zoom_to(self._ladder.index + 1, pos)
            return
        # A box out in the overscroll margin lands clamped by the new, smaller
        # margin, so its centre can shift: accepted, the image is what one zooms to.
        # The box is in scene units, so its long side stretches the way the image's does.
        size = Size(max(1, math.ceil(rect.width())), max(1, math.ceil(rect.height())))
        size = displayed_size(size, self._pixel_aspect)
        moved = self._ladder.set_index(largest_fitting(size, self._viewport_size()))
        self._apply_scale()
        self.centerOn(rect.center())
        if moved:
            self.zoom_changed.emit(self.scale)

    def _cancel_zoom_box(self) -> None:
        self._zoom_origin = None
        if self._zoom_band is not None:
            self._scene.removeItem(self._zoom_band)
            self._zoom_band = None

    def _end_pan(self) -> None:
        if self._panning:
            self._panning = False
            self._pan_button = Qt.NoButton
            self.viewport().unsetCursor()
            # The pan cursor was pushed over whatever the tool had asked for,
            # so the tool's answer has to be asked for again rather than
            # assumed still applied.
            self._tool_cursor = None
            if self._stroking and self._hover_pos is not None:
                # Moves skip the tick position while panning, and a pan that
                # hits the end of the scroll range moves the pointer off the
                # image point it started on, so a held spray would otherwise
                # tick where the pointer was until it next moved.
                self._tick_x, self._tick_y, _ = self.image_position(self._hover_pos)
                self._tick_pos = QPoint(self._hover_pos)


#: Re-exported so callers and tests have one import site for the ladder the
#: canvas is actually driving.
__all__ = [
    "CHECKER_SIZE",
    "PIXEL_GRID_ALPHA",
    "PIXEL_GRID_MIN_SCALE",
    "SELECTION_ANT_DASH",
    "SELECTION_SHADE_ALPHA",
    "SELECTION_SHADE_COLOUR",
    "SELECTION_ANT_PERIOD_MS",
    "SELECTION_OVERLAY_MARGIN",
    "ZOOM",
    "ZOOM_STEPS",
    "SCROLL_HORIZONTAL",
    "SCROLL_VERTICAL",
    "TOOL_SIZE",
    "CanvasItem",
    "CanvasWidget",
    "DEFAULT_WHEEL_BINDINGS",
    "WHEEL_SLOTS",
    "bindings_from_slots",
    "FootprintItem",
    "footprint_path",
    "wheel_action",
]
