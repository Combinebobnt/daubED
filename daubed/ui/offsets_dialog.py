"""The sprite-offset editor: where a Doom engine hangs this image from.

**Why a dialog rather than the canvas tool it replaces.** Dragging a crosshair
is the obvious gesture and it is genuinely the wrong primary control here.
Real sprite origins are often negative or outside the image rect entirely,
and practically never at exactly (0, 0): they are deliberately off-image, so "where did I
drag it to" is a question the canvas alone cannot answer. Numeric entry and
named presets are what those assets actually want.

**The preview pane is the drag surface, not the canvas.** A second
`DocumentCompositor` here was refused once and revisited on new evidence: the
user asked for the pane itself to drag, not merely to look inert. It drives
its own `OffsetsTool` instance through a `PaneTransform` frozen for the
duration of a gesture, so a drag stays stable under the hand even off-image.
There is still no zoom or pan on this pane: the X/Y boxes beside it are the
precision path, an exact value and a one-pixel-per-arrow-press undo step, so
the fit-to-content drag only has to get you close. The HUD view's pane drags
too, through the same tool: there the gesture moves the image on the screen.

**Modeless, applied live, Close only.** Forced rather than chosen: every edit
here goes through `core.history.commands.set_offsets`, which records an undo
step the moment it lands, so a Cancel button would have to unwind a history
item, which nothing in this program does. Ctrl+Z is the cancel.

**A tool window, so the main window's keys still work.** As a plain dialog it
was its own top-level window, and while it had focus no main-window shortcut
fired: a tool letter did nothing and Ctrl+Z could not undo. As a tool window
of the main window, tool keys and modified sequences such as Ctrl+Z reach the
window from any control here (the X and Y boxes keep Ctrl+Z for their own
text). Return, keypad Enter and Delete stay the dialog's: the first two are
its buttons' keys, and Delete would otherwise erase the canvas selection from
a key nobody aimed at the canvas.

**"No offset at all" and "an offset of (0, 0)" are different states**, which
is what the checkbox is for and why it is not merely a convenience. The save
path writes a `grAb` chunk for the second and none for the first, so opening
this on a plain PNG and closing it again must not add one. The tool's own
release handler already guards the equivalent click-on-the-default-handle
case; this is the same guard on the same distinction, reached a second way.

**A reference image ghosts over this one** so frames of one animation, or
rotations of one actor, line up with each other rather than each against the
ground line alone. Both hang from one shared thing position by their own
origins, so the ghost's top-left sits at this image's origin minus the
reference's, and **it moves with the crosshair while dragging**: drag until
the art lines up. It is drawn *over* the image, where the canvas onion skin
draws its ghosts *under* the current frame. The difference is deliberate:
onion skin judges motion, this judges registration, and sprite art is opaque,
so a ghost under it would vanish exactly where the two overlap. The reference
is another open document (a file has to be open to be one), held by uid and
re-resolved on every refresh like the active one.

**Refreshing must never write.** The window calls `refresh_from_document`
after anything that can move the offset, including the history change this
dialog's own commit causes, so a refresh that reported its restated values as
edits would drive a second commit per commit. Every control is restated behind
`blockSignals`, which is what makes that round trip terminate.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

from PyQt5.QtCore import QPointF, QRectF, Qt
from PyQt5.QtGui import QBrush, QColor, QPainter, QPalette, QPen
from PyQt5.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialogButtonBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QSlider,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from daubed.core import sprite_names
from daubed.core.geometry import Point
from daubed.core.history import commands
from daubed.render.compositor import DocumentCompositor
from daubed.render.frame_view import FUTURE_TINT, tinted
from daubed.tools.base import ToolContext
from daubed.tools.offsets import OffsetsTool
from daubed.ui import themes
from daubed.ui.canvas_widget import (
    OFFSET_CROSSHAIR_REACH,
    SELECTION_ANT_DARK,
    SELECTION_ANT_LIGHT,
    checker_pixmap,
)
from daubed.ui.document_strip import contrast_ratio
from daubed.ui.tool_window import ToolWindowDialog
from daubed.ui.toolbars import OptionSpinBox

#: The dialog's own size. Stated rather than left to the layout for the reason
#: the settings dialog states its own: Qt's size hint for a panel of small
#: controls is smaller than the thing is usable at.
DEFAULT_DIALOG_SIZE = (640, 600)

#: The preview pane's minimum height, the floor it will not shrink below now
#: that it grows with the dialog. Width follows the dialog.
PREVIEW_HEIGHT = 170

#: Blank space kept around the previewed content, in preview pixels, so a
#: crosshair sitting exactly on the content's edge is not half off the pane.
PREVIEW_MARGIN = 10

#: The widest offset a file can carry, which is the widest one this can set.
#: A `grAb` payload is two big-endian **signed** 32-bit integers, so this is
#: the format's own bound rather than a limit invented here, and it is why the
#: boxes are not clamped to the image: an origin above and left of its own
#: bitmap is how a tall sprite is hung, and real sprite sets carry them.
OFFSET_LIMIT = 2**31 - 1

#: Shown in place of a value when there is no document to have one.
NO_DOCUMENT_TEXT = "Open an image to set its sprite origin."

HAS_OFFSET_TEXT = "This image has a sprite origin"

#: The reference ghost's opacity, in percent: the default and the range.
DEFAULT_REFERENCE_OPACITY = 50
REFERENCE_OPACITY_RANGE = (10, 90)

REFERENCE_NONE = "None"
REFERENCE_PREVIOUS = "Previous frame"
REFERENCE_TIP = (
    "Ghost another open image over this one, both hung from the same spot by "
    "their own origins, to line frames up with each other. Open the other "
    "frames first. Previous frame picks, by Doom sprite name (TROOB1 after "
    "TROOA1), the nearest earlier frame at the same rotation, else the next."
)
USE_ITS_OFFSETS_TEXT = "&Use Its Offsets"
USE_ITS_OFFSETS_TIP = "Give this image the reference's sprite origin."
USE_ITS_OFFSETS_NO_ORIGIN_TIP = "The reference has no sprite origin to give."
REFERENCE_IS_ACTIVE_NOTE = "This is the reference image."
REFERENCE_NO_ORIGIN_NOTE = "{name} has no sprite origin; shown at 0, 0."
REFERENCE_PREVIOUS_NOTE = "Comparing with {name}."
REFERENCE_NO_FRAME_NOTE = "No earlier or later frame of {prefix}, rotation {rotation}, is open."
REFERENCE_NOT_A_SPRITE_NOTE = "This image's file name is not a sprite name like TROOA1."

#: The Copy/Apply row's label, empty and filled.
NOTHING_COPIED_TEXT = "Nothing copied"
COPIED_TEXT = "Copied: {x}, {y}"

HAS_OFFSET_TIP = (
    "Unticked, the image carries no origin at all, which is different from an "
    "origin of 0, 0: the saved file gets no grAb chunk rather than one reading "
    "zero. Ticking it records the origin the boxes below show."
)

#: The screen the HUD view places the image on, in screen pixels.
HUD_SCREEN_SIZE = (320, 200)

#: Where each game's status bar starts, as screen rows: 200 minus the bar's
#: height (Doom 32, Hexen 38, Heretic 42). Drawn as guides because three of
#: the weapon presets sit the image on exactly these rows.
HUD_STATUS_BAR_ROWS = (168, 162, 158)

#: The contrast each status bar guide must reach against both checkerboard
#: colours, the usual minimum for a non-text UI mark. Plain `Mid` measures
#: 1.56 to 1.98:1 against Light's checkerboard and 1.35 to 1.73:1 against
#: Dark's.
HUD_GUIDE_MIN_CONTRAST = 3.0


def hud_guide_colour(palette: QPalette, backgrounds) -> QColor:
    """`Mid`, moved in lightness only as far as it takes to clear
    `HUD_GUIDE_MIN_CONTRAST` against every colour in `backgrounds`, so the
    dashed guides stay a secondary grey rather than becoming the outline's
    `WindowText`. A palette whose `Mid` already clears it is returned as is.

    Both directions are tried, nearest first, because moving away from the
    backgrounds can be a dead end: Dark's `Mid` is darker than its
    checkerboard, and no colour darker than that checkerboard reaches 3:1
    against it.
    """
    backgrounds = [QColor(colour) for colour in backgrounds]

    def clears(colour: QColor) -> bool:
        return all(
            contrast_ratio(colour, background) >= HUD_GUIDE_MIN_CONTRAST
            for background in backgrounds
        )

    colour = QColor(palette.color(QPalette.Mid))
    if clears(colour):
        return colour
    hue, saturation, lightness, alpha = colour.getHslF()
    # Bounded: 50 steps of 0.02 spans the whole lightness range.
    for step in range(1, 51):
        for sign in (-1, 1):
            moved = lightness + sign * step * 0.02
            if not 0.0 <= moved <= 1.0:
                continue
            candidate = QColor.fromHslF(max(hue, 0.0), saturation, moved, alpha)
            if clears(candidate):
                return candidate
    return QColor(palette.color(QPalette.WindowText))


#: What the HUD view is, stated because it is easy to mistake for more. The
#: placement is SLADE's HUD view, not the engine's: no psprite position and no
#: weapon bob, just the image's top-left at minus its offset.
HUD_VIEW_NOTE = (
    "The image's top-left corner sits at minus its offset "
    "on a 320x200 screen, with the Doom, Hexen and Heretic status bar tops "
    "marked. Not an in-game render: the engine's own weapon position "
    "(WEAPONTOP) and weapon bob are not modelled."
)

SPRITE_VIEW_LABEL = "Sprite"
HUD_VIEW_LABEL = "HUD"

#: What the preset combo shows before a preset has been picked. Not a preset
#: itself: an offset the user typed is not "Top-left" merely because it
#: happens to read (0, 0), and a combo that named one would claim the value
#: came from somewhere it did not.
PRESET_PROMPT = "Move to..."

PRESETS_TIP = (
    "Put the origin at a named spot, worked out from the active image's size. "
    "With several images selected, each can take it from its own size."
)


PRESET_TOP_LEFT = "Top-left"
PRESET_CENTRE = "Image centre"
PRESET_BOTTOM_CENTRE = "Bottom-centre"
PRESET_MONSTER = "Monster"
PRESET_MONSTER_GL = "Monster (GL-friendly)"
PRESET_PROJECTILE = "Projectile"
PRESET_WEAPON_FULLSCREEN = "HUD/Weapon (fullscreen)"
PRESET_WEAPON_DOOM = "HUD/Weapon (Doom)"
PRESET_WEAPON_HERETIC = "HUD/Weapon (Heretic)"
PRESET_WEAPON_HEXEN = "HUD/Weapon (Hexen)"

#: Every preset, in combo order: this program's own three, then the seven
#: that match SLADE's Modify Offsets presets, in SLADE's own order.
PRESETS: tuple[str, ...] = (
    PRESET_TOP_LEFT,
    PRESET_CENTRE,
    PRESET_BOTTOM_CENTRE,
    PRESET_MONSTER,
    PRESET_MONSTER_GL,
    PRESET_PROJECTILE,
    PRESET_WEAPON_FULLSCREEN,
    PRESET_WEAPON_DOOM,
    PRESET_WEAPON_HERETIC,
    PRESET_WEAPON_HEXEN,
)

#: Status bar height per weapon preset, added to the fullscreen formula's y.
_STATUS_BAR_HEIGHT = {
    PRESET_WEAPON_FULLSCREEN: 0,
    PRESET_WEAPON_DOOM: 32,
    PRESET_WEAPON_HERETIC: 42,
    PRESET_WEAPON_HEXEN: 38,
}


def preset_offsets(size, name: str) -> Point:
    """Where `name` puts the origin on an image of `size`.

    Qt-free and taking a `Size` rather than a document, so the arithmetic is
    testable without a widget or a file.

    **Two rounding rules, one per family, and that is deliberate.** This
    program's own three round half-up, borrowed from
    `core.geometry.offset_after_resize` so an odd-width image centres the same
    way whichever route the number arrives by (Python's `round` is banker's
    rounding and would make widths 5 and 7 disagree about their middle). The
    seven SLADE presets truncate toward zero instead, because they match
    SLADE's Modify Offsets presets and SLADE truncates; rounding them here
    would make a sprite set up in one editor land a pixel off in the other.
    The four weapon presets truncate their whole x sum, as that dialog does,
    so a 5-wide weapon's x is -157, not 2 - 160.

    Bottom-centre is the image's bottom *edge*, row `h`, not its last row
    `h - 1`, and claims nothing about where an engine stands a sprite. Monster
    is the one that does: `h - 4` sinks it four pixels into the floor.
    Projectile can coincide with Image centre, and Monster (GL-friendly) with
    Bottom-centre, wherever the size is even; they part on odd sizes, which
    is why both stay.
    """
    if name == PRESET_TOP_LEFT:
        return Point(0, 0)
    half_w = int(math.floor(size.w / 2 + 0.5))
    if name == PRESET_CENTRE:
        return Point(half_w, int(math.floor(size.h / 2 + 0.5)))
    if name == PRESET_BOTTOM_CENTRE:
        return Point(half_w, size.h)
    # Sizes are never negative, so floor division is SLADE's truncation.
    half = size.w // 2
    if name == PRESET_MONSTER:
        return Point(half, size.h - 4)
    if name == PRESET_MONSTER_GL:
        return Point(half, size.h)
    if name == PRESET_PROJECTILE:
        return Point(half, size.h // 2)
    if name in _STATUS_BAR_HEIGHT:
        # SLADE's dialog truncates the whole sum toward zero, not the half, so
        # odd widths under 320 land one greater than `half - 160` would.
        return Point(int(size.w / 2 - 160), size.h - 200 + _STATUS_BAR_HEIGHT[name])
    raise KeyError(name)


@dataclass(frozen=True)
class Reference:
    """The image both panes ghost over the active one, or nothing.

    `at` is its origin, or the (0, 0) default when it carries none, the same
    default the canvas crosshair shows.
    """

    document: object = None
    at: Point = Point(0, 0)
    opacity: float = DEFAULT_REFERENCE_OPACITY / 100
    tint: bool = True


def paint_reference(painter: QPainter, reference: Reference, into: QRectF) -> None:
    """Draw the reference's composite into `into` at its opacity, tinted
    with the onion skin's later-frame colour when asked.

    Composited afresh on every paint, never a held `QImage`, for the reason
    `SpritePreview.paintEvent` gives.
    """
    target = into.toAlignedRect()
    if reference.document is None or target.width() <= 0 or target.height() <= 0:
        return
    image = DocumentCompositor(reference.document).composite()
    if reference.tint:
        image = tinted(image, FUTURE_TINT)
    mode = (
        Qt.SmoothTransformation if target.width() < image.width() else Qt.FastTransformation
    )
    painter.save()
    painter.setOpacity(reference.opacity)
    painter.drawImage(
        target.topLeft(),
        image.scaled(target.width(), target.height(), Qt.IgnoreAspectRatio, mode),
    )
    painter.restore()


class PaneTransform:
    """The image-pixel-to-pane-pixel mapping a paint or a hit-test uses.

    Built once by `SpritePreview._transform()` from `content_rect()` and the
    widget rect, so painting and (later) hit-testing read the same numbers
    instead of each keeping its own inline copy to drift out of step.
    """

    def __init__(self, scale: float, left: float, top: float, content: QRectF) -> None:
        self.scale = scale
        self.left = left
        self.top = top
        self.content = content

    def to_pane(self, x: float, y: float) -> QPointF:
        return QPointF(
            self.left + (x - self.content.left()) * self.scale,
            self.top + (y - self.content.top()) * self.scale,
        )

    def to_image(self, px: float, py: float) -> Point:
        """The image pixel a pane point falls on.

        Floors rather than rounds: at scale < 1 a pane pixel covers several
        image pixels, and the pixel wanted is the one the pointer is over,
        not the nearest by distance.
        """
        return Point(
            int(math.floor(self.content.left() + (px - self.left) / self.scale)),
            int(math.floor(self.content.top() + (py - self.top) / self.scale)),
        )


class SpritePreview(QWidget):
    """The image with its origin marked, and the row that origin sits on.

    **A drag surface of its own now**, driven by an `OffsetsTool` the dialog
    owns rather than shared with the canvas's: the canvas cancels a live tool
    on focus loss, and focus moves here on press, so a shared instance's
    drag state could be reset out from under the gesture.

    **The view covers the origin even when the origin is off the image.** Real
    sprites often have one outside their own bitmap, so a
    pane framed on the image rect alone would show a crosshair pinned to an
    edge, or none at all, on exactly the files that most need looking at.
    """

    def __init__(self, tool: OffsetsTool, show_offset_preview, on_release) -> None:
        super().__init__()
        # No longer a fixed-height strip: the pane grows with the dialog, and
        # a modest floor (the old fixed height) keeps it usable when the
        # dialog is at its own minimum.
        self.setMinimumHeight(PREVIEW_HEIGHT)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._document = None
        self._at: Point | None = None
        #: A drag in progress, alongside `_at`'s committed value, for the same
        #: reason the canvas keeps `_offset_marker` and `_offset_preview`
        #: apart: a `refresh_from_document` landing mid-gesture writes `_at`
        #: and must not overwrite the point under the hand.
        self._dragging_at: Point | None = None
        #: The transform frozen at press, held for the whole gesture and
        #: dropped on release. `content_rect` widens to hold the origin, so
        #: recomputing mid-drag would shrink the fit scale as the origin is
        #: dragged off-image and slide the artwork under the cursor while it
        #: is still pressed.
        self._press_transform: PaneTransform | None = None
        self._press_context: ToolContext | None = None
        self._tool = tool
        self._show_offset_preview = show_offset_preview
        self._on_release = on_release
        self._reference = Reference()

    def set_state(self, document, at: Point | None) -> None:
        """What to draw. Both may be None, which draws an empty pane."""
        self._document = document
        self._at = at
        self.update()

    def set_reference(self, reference: Reference) -> None:
        self._reference = reference
        self.update()

    def reference_rect(self) -> QRectF:
        """Where the reference sits, in the active image's pixels: its origin
        on the active one's (`_shown_at`, so it follows a drag), which puts
        its top-left at `at - ref_at`. Empty with no reference."""
        reference = self._reference
        at = self._shown_at
        if reference.document is None or self._document is None or at is None:
            return QRectF()
        size = reference.document.size
        return QRectF(
            float(at.x - reference.at.x),
            float(at.y - reference.at.y),
            float(size.w),
            float(size.h),
        )

    def set_dragging_at(self, point: Point | None) -> None:
        """The pane's own preview slot, mid-drag. Cleared with None, at which
        point display falls back to `_at`."""
        if self._dragging_at == point:
            return
        self._dragging_at = point
        self.update()

    @property
    def _shown_at(self) -> Point | None:
        """The drag wins over the document's committed value, the same
        precedence `CanvasWidget._shown_offset` uses."""
        return self._dragging_at if self._dragging_at is not None else self._at

    # ------------------------------------------------------------------
    # Drag surface
    # ------------------------------------------------------------------

    def mousePressEvent(self, event) -> None:
        """Freeze the transform, build a context and hand the press to the
        tool. Nothing to press on with no document open."""
        if self._document is None:
            return
        transform = self._transform()
        if transform is None:
            return
        self._press_transform = transform
        self._press_context = ToolContext(
            document=self._document,
            scale=transform.scale,
            show_offset_preview=self._show_offset_preview,
        )
        point = transform.to_image(event.pos().x(), event.pos().y())
        self._tool.on_press(self._press_context, point.x, point.y)

    def mouseMoveEvent(self, event) -> None:
        """Map through the *held* transform, never a recomputed one."""
        if self._press_transform is None:
            return
        point = self._press_transform.to_image(event.pos().x(), event.pos().y())
        self._tool.on_move(self._press_context, point.x, point.y)

    def mouseReleaseEvent(self, event) -> None:
        """Land the gesture, then let the next paint recompute the transform.

        The tool commits internally through `commands.set_offsets` and
        reports nothing back, so `_on_release` is called unconditionally: it
        is a harmless refresh when the release recorded nothing, which is the
        click-on-the-handle-without-moving case.
        """
        if self._press_transform is None:
            return
        point = self._press_transform.to_image(event.pos().x(), event.pos().y())
        self._tool.on_release(self._press_context, point.x, point.y)
        self._press_transform = None
        self._press_context = None
        self._on_release()

    def content_rect(self) -> QRectF:
        """The image extent, widened to hold the origin, in image pixels.

        Separate from `paintEvent` so the framing can be asserted without
        rendering: the off-image case is the one worth pinning and it is a
        fact about this rect, not about ink.

        **Bounded by hand rather than with `QRectF.united`.** A point is a
        zero-size rect, and `united` treats a zero-size rect as empty and
        returns the other one unchanged, so the union reads as correct and
        silently never widens: measured, an origin at (-20, 30) on an 8x6
        image still framed as 8x6.

        **`_shown_at`, not `_at` alone.** A drag in progress has to widen
        this the same way a committed offset does, or there is nothing for
        an unfrozen transform to drift against: drag outward, this rect
        grows, the fit scale shrinks, and the artwork slides under the
        cursor while it is still pressed. `mousePressEvent` freezes the
        transform this feeds precisely because it does grow.

        The reference's rect widens it too, by the same hand-bounding.
        """
        if self._document is None:
            return QRectF()
        size = self._document.size
        left, top = 0.0, 0.0
        right, bottom = float(size.w), float(size.h)
        at = self._shown_at
        if at is not None:
            left = min(left, float(at.x))
            top = min(top, float(at.y))
            right = max(right, float(at.x))
            bottom = max(bottom, float(at.y))
        ghost = self.reference_rect()
        if not ghost.isEmpty():
            left = min(left, ghost.left())
            top = min(top, ghost.top())
            right = max(right, ghost.right())
            bottom = max(bottom, ghost.bottom())
        return QRectF(left, top, right - left, bottom - top)

    def _transform(self) -> PaneTransform | None:
        """The mapping for the current content and widget rect, or `None` with
        nothing to show.

        Fit-to-content: `scale` is whichever axis is tighter, and the content
        is centred in the margin-inset box either way.
        """
        content = self.content_rect()
        if self._document is None or content.isEmpty():
            return None
        box = QRectF(self.rect()).adjusted(
            PREVIEW_MARGIN, PREVIEW_MARGIN, -PREVIEW_MARGIN, -PREVIEW_MARGIN
        )
        scale = min(box.width() / content.width(), box.height() / content.height())
        left = box.left() + (box.width() - content.width() * scale) / 2.0
        top = box.top() + (box.height() - content.height() * scale) / 2.0
        return PaneTransform(scale, left, top, content)

    def paintEvent(self, event) -> None:
        """Draw the pane, compositing afresh every time.

        **Never a held `QImage`.** The one the compositor returns is a view
        over a buffer it may reallocate, so keeping it across paints is the
        Qt-allocated-buffer trap: the two views would silently disagree the
        first time the document resized.
        """
        painter = QPainter(self)
        painter.fillRect(self.rect(), self.palette().window())
        # The held transform wins while a gesture is live: recomputing here
        # would let `content_rect` widen as the origin is dragged off-image
        # and slide the artwork under the cursor while it is still pressed.
        transform = (
            self._press_transform
            if self._press_transform is not None
            else self._transform()
        )
        if transform is None:
            painter.end()
            return

        size = self._document.size
        image_rect = QRectF(
            transform.to_pane(0.0, 0.0), transform.to_pane(float(size.w), float(size.h))
        )
        self._paint_image(painter, image_rect)
        ghost = self.reference_rect()
        if not ghost.isEmpty():
            paint_reference(
                painter,
                self._reference,
                QRectF(
                    transform.to_pane(ghost.left(), ghost.top()),
                    transform.to_pane(ghost.right(), ghost.bottom()),
                ),
            )

        at = self._shown_at
        if at is not None:
            self._paint_ground_line(painter, transform.to_pane(0.0, float(at.y)).y())
            self._paint_crosshair(painter, transform.to_pane(float(at.x), float(at.y)))
        painter.end()

    def _paint_image(self, painter: QPainter, into: QRectF) -> None:
        """Blit the composite at the pane's scale, over a checkerboard.

        The canvas's own resampling split, for its own reason: bilinear
        minification drops features narrower than its sample spacing, so a
        reduction goes through `QImage.scaled`'s area-weighted path, while a
        magnified sprite is nearest-neighbour because the pixels are the
        subject.
        """
        target = into.toAlignedRect()
        if target.width() <= 0 or target.height() <= 0:
            return
        painter.fillRect(target, QBrush(checker_pixmap()))
        image = DocumentCompositor(self._document).composite()
        mode = (
            Qt.SmoothTransformation
            if target.width() < image.width()
            else Qt.FastTransformation
        )
        painter.drawImage(
            target.topLeft(),
            image.scaled(target.width(), target.height(), Qt.IgnoreAspectRatio, mode),
        )
        pen = QPen(self.palette().mid().color(), 1)
        pen.setCosmetic(True)
        painter.setPen(pen)
        painter.drawRect(target.adjusted(0, 0, -1, -1))

    def _paint_ground_line(self, painter: QPainter, y: float) -> None:
        """The row the origin sits on, drawn right across the pane.

        Descriptive only: it marks the row the origin is on, which is the
        floor a thing stands on, and leaves where that should be to the
        presets and the user.

        Dashed through an explicit pattern rather than the named pen style,
        which spells the length in pen widths and so changes with the width.
        """
        pen = QPen(self.palette().mid().color(), 1)
        pen.setCosmetic(True)
        pen.setDashPattern([4.0, 4.0])
        painter.setPen(pen)
        painter.drawLine(
            QPointF(float(self.rect().left()), y),
            QPointF(float(self.rect().right()), y),
        )

    def _paint_crosshair(self, painter: QPainter, at: QPointF) -> None:
        """The canvas's own crosshair, at the canvas's own size.

        `OFFSET_CROSSHAIR_REACH` is imported rather than restated: it and the
        tool's grab radius are already two constants that have to stay equal,
        and a third copy here would be a third place for them to drift.
        """
        painter.save()
        painter.setRenderHint(QPainter.Antialiasing, False)
        reach = OFFSET_CROSSHAIR_REACH
        for colour, width in ((SELECTION_ANT_DARK, 3), (SELECTION_ANT_LIGHT, 1)):
            pen = QPen(colour, width)
            pen.setCosmetic(True)
            painter.setPen(pen)
            painter.drawLine(
                QPointF(at.x() - reach, at.y()), QPointF(at.x() + reach, at.y())
            )
            painter.drawLine(
                QPointF(at.x(), at.y() - reach), QPointF(at.x(), at.y() + reach)
            )
        painter.restore()


class HudPreview(QWidget):
    """The image placed on a 320x200 screen.

    **The placement is `screen = -offset`, and nothing more.** The image's
    top-left corner lands at `(-offset_x, -offset_y)` with (0, 0) at the
    screen's top-left, which is why weapon offsets are normally negative. It
    is the same rule the Sprite pane draws, image at minus the offset from the
    anchor, with the screen's corner as the anchor instead of the thing's
    position. The engine's own psprite position and bob are not modelled, and
    the dialog says so beside the pane.

    **A drag surface too, by grab-and-move rather than place.** A press
    anywhere on the pane grabs the image, and dragging by (dx, dy) screen
    pixels sets the offset to `start - (dx, dy)`. It drives the same
    `OffsetsTool` as the Sprite pane, through a reflected point: the press
    hands the tool the current origin, which always lands on its handle, so
    a click without movement records nothing, exactly as there.
    Clipped to the screen, because what falls outside it is not on screen.
    """

    def __init__(self, tool: OffsetsTool, show_offset_preview, on_release) -> None:
        super().__init__()
        self.setMinimumHeight(PREVIEW_HEIGHT)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setCursor(Qt.OpenHandCursor)
        self._document = None
        self._at: Point | None = None
        #: A drag in progress, kept apart from `_at` for `SpritePreview`'s reason.
        self._dragging_at: Point | None = None
        #: Transform, origin and pane position frozen at press; None when idle.
        self._press_transform: PaneTransform | None = None
        self._press_context: ToolContext | None = None
        self._press_origin: Point | None = None
        self._press_pos: QPointF | None = None
        self._tool = tool
        self._show_offset_preview = show_offset_preview
        self._on_release = on_release
        self._reference = Reference()

    def set_state(self, document, at: Point | None) -> None:
        """What to draw. Both may be None, which draws the empty screen."""
        self._document = document
        self._at = at
        self.update()

    def set_dragging_at(self, point: Point | None) -> None:
        """The pane's own preview slot, mid-drag; None falls back to `_at`."""
        if self._dragging_at == point:
            return
        self._dragging_at = point
        self.update()

    @property
    def _shown_at(self) -> Point | None:
        return self._dragging_at if self._dragging_at is not None else self._at

    # ------------------------------------------------------------------
    # Drag surface
    # ------------------------------------------------------------------

    def _reflected(self, pos) -> Point:
        """The offset for the pointer at `pos`: the press origin minus the
        travel in whole screen pixels, truncated toward zero so a sub-pixel
        jiggle either way is not a move."""
        scale = self._press_transform.scale
        dx = int((pos.x() - self._press_pos.x()) / scale)
        dy = int((pos.y() - self._press_pos.y()) / scale)
        return Point(self._press_origin.x - dx, self._press_origin.y - dy)

    def mousePressEvent(self, event) -> None:
        if self._document is None or self._at is None:
            return
        transform = self._transform()
        self._press_transform = transform
        self._press_context = ToolContext(
            document=self._document,
            scale=transform.scale,
            show_offset_preview=self._show_offset_preview,
        )
        self._press_origin = OffsetsTool.current(self._document)
        self._press_pos = QPointF(event.pos())
        self.setCursor(Qt.ClosedHandCursor)
        self._tool.on_press(
            self._press_context, self._press_origin.x, self._press_origin.y
        )

    def mouseMoveEvent(self, event) -> None:
        if self._press_transform is None:
            return
        point = self._reflected(event.pos())
        self._tool.on_move(self._press_context, point.x, point.y)

    def mouseReleaseEvent(self, event) -> None:
        """Land the gesture; `_on_release` runs unconditionally, as on the
        Sprite pane, since the tool reports nothing back."""
        if self._press_transform is None:
            return
        point = self._reflected(event.pos())
        self._tool.on_release(self._press_context, point.x, point.y)
        self._press_transform = None
        self._press_context = None
        self._press_origin = None
        self._press_pos = None
        self.setCursor(Qt.OpenHandCursor)
        self._on_release()

    def set_reference(self, reference: Reference) -> None:
        self._reference = reference
        self.update()

    def reference_rect(self) -> QRectF:
        """The reference at minus its own offset, the same rule as the image."""
        reference = self._reference
        if reference.document is None or self._document is None:
            return QRectF()
        size = reference.document.size
        return QRectF(
            -float(reference.at.x), -float(reference.at.y), float(size.w), float(size.h)
        )

    def image_rect(self) -> QRectF:
        """Where the image sits, in screen pixels, or an empty rect with no
        document. Separate from `paintEvent` so the placement can be asserted
        without rendering."""
        at = self._shown_at
        if self._document is None or at is None:
            return QRectF()
        size = self._document.size
        return QRectF(-float(at.x), -float(at.y), float(size.w), float(size.h))

    def _transform(self) -> PaneTransform:
        """Screen pixels to pane pixels: the whole screen, fit and centred."""
        screen = QRectF(0.0, 0.0, *map(float, HUD_SCREEN_SIZE))
        box = QRectF(self.rect()).adjusted(
            PREVIEW_MARGIN, PREVIEW_MARGIN, -PREVIEW_MARGIN, -PREVIEW_MARGIN
        )
        scale = max(
            min(box.width() / screen.width(), box.height() / screen.height()), 1e-6
        )
        left = box.left() + (box.width() - screen.width() * scale) / 2.0
        top = box.top() + (box.height() - screen.height() * scale) / 2.0
        return PaneTransform(scale, left, top, screen)

    def paintEvent(self, event) -> None:
        """Draw the screen, the image on it, and the status bar guides.

        Composites afresh every time, never a held `QImage`, for the reason
        `SpritePreview.paintEvent` gives.
        """
        painter = QPainter(self)
        painter.fillRect(self.rect(), self.palette().window())
        transform = self._transform()
        width, height = HUD_SCREEN_SIZE
        screen = QRectF(
            transform.to_pane(0.0, 0.0), transform.to_pane(float(width), float(height))
        )
        painter.fillRect(screen, QBrush(checker_pixmap()))

        placed = self.image_rect()
        if not placed.isEmpty():
            target = QRectF(
                transform.to_pane(placed.left(), placed.top()),
                transform.to_pane(placed.right(), placed.bottom()),
            ).toAlignedRect()
            if target.width() > 0 and target.height() > 0:
                image = DocumentCompositor(self._document).composite()
                mode = (
                    Qt.SmoothTransformation
                    if target.width() < image.width()
                    else Qt.FastTransformation
                )
                painter.save()
                painter.setClipRect(screen)
                painter.drawImage(
                    target.topLeft(),
                    image.scaled(
                        target.width(), target.height(), Qt.IgnoreAspectRatio, mode
                    ),
                )
                painter.restore()

        ghost = self.reference_rect()
        if not ghost.isEmpty():
            painter.save()
            painter.setClipRect(screen)
            paint_reference(
                painter,
                self._reference,
                QRectF(
                    transform.to_pane(ghost.left(), ghost.top()),
                    transform.to_pane(ghost.right(), ghost.bottom()),
                ),
            )
            painter.restore()

        canvas = themes.active().canvas
        guide = hud_guide_colour(
            self.palette(), (canvas.checker_light, canvas.checker_dark)
        )
        pen = QPen(guide, 1)
        pen.setCosmetic(True)
        pen.setDashPattern([4.0, 4.0])
        painter.setPen(pen)
        for row in HUD_STATUS_BAR_ROWS:
            y = transform.to_pane(0.0, float(row)).y()
            painter.drawLine(QPointF(screen.left(), y), QPointF(screen.right(), y))
        outline = QPen(self.palette().windowText().color(), 1)
        outline.setCosmetic(True)
        painter.setPen(outline)
        painter.drawRect(screen.toAlignedRect().adjusted(0, 0, -1, -1))
        painter.end()


class OffsetsDialog(ToolWindowDialog):
    """Read and set the open document's sprite origin.

    Holds the window, never a document: the window's current document is a
    property, so re-reading it on every refresh is what keeps this dialog
    correct across a file being opened, closed or replaced underneath it,
    with no reference of its own left dangling at a document that is gone.
    """

    def __init__(self, window) -> None:
        super().__init__(window)
        self._window = window
        self.setWindowTitle("Sprite Offsets")
        #: This dialog's own `OffsetsTool`, not the canvas's. The canvas
        #: cancels a live tool on focus loss, and focus moves here on press,
        #: so a shared instance's drag state could be reset out from under
        #: the gesture. A second instance costs nothing.
        self._tool = OffsetsTool()

        layout = QVBoxLayout(self)

        self.has_offset = QCheckBox(HAS_OFFSET_TEXT)
        self.has_offset.setToolTip(HAS_OFFSET_TIP)
        self.has_offset.toggled.connect(self._on_has_offset_toggled)
        layout.addWidget(self.has_offset)

        form = QFormLayout()
        self.x_box = self._build_spin_box()
        self.y_box = self._build_spin_box()
        form.addRow("&X", self.x_box)
        form.addRow("&Y", self.y_box)
        self.presets = self._build_presets()
        form.addRow("&Preset", self.presets)
        form.addRow(self._build_copy_row())
        layout.addLayout(form)

        self._note = QLabel(NO_DOCUMENT_TEXT)
        self._note.setWordWrap(True)
        layout.addWidget(self._note)

        layout.addWidget(self._build_context_views())

        # No `addStretch` here: the sprite preview above is now the
        # expanding widget, and a stretch would compete with it for spare
        # vertical space and win, leaving the pane pinned at its old height.
        self._buttons = QDialogButtonBox(QDialogButtonBox.Close)
        self._buttons.rejected.connect(self.close)
        layout.addWidget(self._buttons)

        self.resize(*DEFAULT_DIALOG_SIZE)
        self.refresh_from_document()

    def _build_spin_box(self) -> OptionSpinBox:
        """One of the two coordinate boxes.

        `OptionSpinBox` rather than a plain `QSpinBox` for the reason the tool
        strip uses it: a focused spin box claims unmodified letters through
        `ShortcutOverride`, so every single-key tool shortcut would die
        silently while this dialog held focus. That pays off only because the
        dialog is a tool window of the main window: as a plain dialog no
        window shortcut reaches it at all, whichever control has focus.

        **`setKeyboardTracking(False)` is load-bearing, not tidiness.** With
        tracking on, typing `-161` emits `valueChanged` at `-1`, `-16` and
        `-161`, and each one records its own undo step: three history items
        for one edit, which is the same per-keystroke-write mistake the
        offsets tool's first draft made per mouse-move.
        """
        box = OptionSpinBox()
        box.setRange(-OFFSET_LIMIT, OFFSET_LIMIT)
        box.setKeyboardTracking(False)
        box.valueChanged.connect(self._on_value_changed)
        return box

    def _build_presets(self) -> QComboBox:
        """The named origins, every one live.

        **The combo never rests on a preset.** It returns to a prompt after
        every pick, because it is a set of actions rather than a state: an
        offset the user then typed or dragged is not still "Image centre", and
        a combo that kept showing one would be describing the document
        wrongly. That also makes picking the same preset twice work, which a
        `currentIndexChanged` on a sticky combo silently would not.
        """
        combo = QComboBox()
        combo.setToolTip(PRESETS_TIP)
        combo.addItem(PRESET_PROMPT)
        for name in PRESETS:
            combo.addItem(name)
        combo.activated.connect(self._on_preset_picked)
        return combo

    def _on_preset_picked(self, index: int) -> None:
        """Record the picked preset, then put the prompt back.

        `activated` rather than `currentIndexChanged`: the latter also fires
        when `refresh_from_document` resets the combo, and it does not fire at
        all on picking the entry already showing.

        With several images selected in the strip the window asks and may run
        the preset on each, from each one's own size; typed and dragged
        offsets stay on the active image only.
        """
        name = self.presets.itemText(index)
        document = self._window.document
        self.presets.setCurrentIndex(0)
        if document is None or index == 0:
            return
        if self._window.apply_offsets_preset(name):
            return
        self._commit(preset_offsets(document.size, name))

    def _build_copy_row(self) -> QWidget:
        """Copy and Apply, plus what is copied.

        The buttons trigger the window's Image menu actions and mirror their
        enabled state through `QAction.changed`, so a greyed menu item and a
        live button cannot disagree. `setAutoDefault(False)` on both: an
        autoDefault button takes the Enter a spin box passes up, so typing a
        value in X and pressing Enter would fire Apply.
        """
        holder = QWidget()
        row = QHBoxLayout(holder)
        row.setContentsMargins(0, 0, 0, 0)
        self.copy_button = QPushButton("C&opy")
        self.apply_button = QPushButton("&Apply")
        self.copied_label = QLabel(NOTHING_COPIED_TEXT)
        for button, key in self._copy_buttons():
            button.setAutoDefault(False)
            action = self._window._actions.get(key)
            if action is not None:
                button.setToolTip(action.statusTip())
                button.clicked.connect(action.trigger)
                self._window._key_tips.bind(button, key)
                # A bound slot, so Qt disconnects it when this dialog goes.
                action.changed.connect(self._sync_copy_buttons)
        self._sync_copy_buttons()
        row.addWidget(self.copy_button)
        row.addWidget(self.apply_button)
        row.addWidget(self.copied_label, 1)
        return holder

    def _copy_buttons(self):
        return (
            (self.copy_button, "image-offsets-copy"),
            (self.apply_button, "image-offsets-apply"),
        )

    def _sync_copy_buttons(self) -> None:
        """Each button takes its action's enabled state, and the label says
        what Apply would give."""
        for button, key in self._copy_buttons():
            action = self._window._actions.get(key)
            button.setEnabled(action is not None and action.isEnabled())
            # Re-read each time: a greyed action's tip is its reason, which
            # must not outlive the state that put it there.
            if action is not None:
                button.setToolTip(action.statusTip())
        copied = self._window.copied_offsets
        self.copied_label.setText(
            NOTHING_COPIED_TEXT
            if copied is None
            else COPIED_TEXT.format(x=copied.x, y=copied.y)
        )

    def _build_reference_row(self) -> QWidget:
        """Reference combo, opacity, tint and Use Its Offsets, one row.

        Opacity and tint are session-only view habits of this dialog, not
        settings; the dialog is built once per session, so they survive
        closing it.
        """
        #: None, `REFERENCE_PREVIOUS`, or a pinned entry's uid. A uid, never a
        #: document, for the reason the dialog holds the window.
        self._reference_choice = None
        self._reference = Reference()
        holder = QWidget()
        row = QHBoxLayout(holder)
        row.setContentsMargins(0, 0, 0, 0)

        label = QLabel("&Reference:")
        self.reference_choice = QComboBox()
        self.reference_choice.setToolTip(REFERENCE_TIP)
        self.reference_choice.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLength)
        self.reference_choice.setMinimumContentsLength(12)
        self.reference_choice.activated.connect(self._on_reference_picked)
        label.setBuddy(self.reference_choice)

        self.reference_opacity_slider = QSlider(Qt.Horizontal)
        self.reference_opacity = OptionSpinBox()
        low, high = REFERENCE_OPACITY_RANGE
        for control in (self.reference_opacity_slider, self.reference_opacity):
            control.setRange(low, high)
            control.setValue(DEFAULT_REFERENCE_OPACITY)
            control.setToolTip("How strongly the reference shows.")
        self.reference_opacity.setSuffix(" %")
        self.reference_opacity.setKeyboardTracking(False)
        self.reference_opacity_slider.valueChanged.connect(self._on_opacity_slid)
        self.reference_opacity.valueChanged.connect(self._on_opacity_typed)

        self.reference_tint = QCheckBox("&Tint")
        self.reference_tint.setChecked(True)
        self.reference_tint.setToolTip(
            "Tint the reference blue, the onion skin's colour, so it reads apart "
            "from this image."
        )
        self.reference_tint.toggled.connect(self._restate_reference)

        self.use_its_offsets = QPushButton(USE_ITS_OFFSETS_TEXT)
        self.use_its_offsets.setAutoDefault(False)
        self.use_its_offsets.clicked.connect(self._on_use_its_offsets)

        row.addWidget(label)
        row.addWidget(self.reference_choice, 1)
        row.addWidget(QLabel("Opacity"))
        row.addWidget(self.reference_opacity_slider)
        row.addWidget(self.reference_opacity)
        row.addWidget(self.reference_tint)
        row.addWidget(self.use_its_offsets)
        return holder

    def _on_opacity_slid(self, value: int) -> None:
        self.reference_opacity.show_value(value)
        self._restate_reference()

    def _on_opacity_typed(self, value: int) -> None:
        blocked = self.reference_opacity_slider.blockSignals(True)
        self.reference_opacity_slider.setValue(value)
        self.reference_opacity_slider.blockSignals(blocked)
        self._restate_reference()

    def _on_reference_picked(self, index: int) -> None:
        self._reference_choice = self.reference_choice.itemData(index)
        self._refresh_reference(self._window.document)

    def _restate_reference(self, *_args) -> None:
        """Opacity or tint moved: repaint with the same reference."""
        self._reference = Reference(
            self._reference.document,
            self._reference.at,
            self.reference_opacity.value() / 100,
            self.reference_tint.isChecked(),
        )
        self.sprite_preview.set_reference(self._reference)
        self.hud_preview.set_reference(self._reference)

    def _refresh_reference(self, document) -> None:
        """Rebuild the combo, resolve the reference and restate the row.

        Never writes, like every refresh here. A pinned image no longer open
        falls back to None; a pinned image that became the active one shows
        nothing and says so.

        Skipped while hidden, since the window refreshes this on every stroke
        and switch whether or not it is showing; `showEvent` catches it up.
        """
        if not self.isVisible():
            if self._reference.document is not None:
                self._reference = Reference(
                    None, Point(0, 0), self._reference.opacity, self._reference.tint
                )
                self.sprite_preview.set_reference(self._reference)
                self.hud_preview.set_reference(self._reference)
            return
        entries =self._window.open_documents() if document is not None else []
        active = self._window.active_uid
        uids = {uid for uid, _name, _path, _doc in entries}
        if self._reference_choice not in (None, REFERENCE_PREVIOUS) and (
            self._reference_choice not in uids
        ):
            self._reference_choice = None

        combo = self.reference_choice
        blocked = combo.blockSignals(True)
        combo.clear()
        combo.addItem(REFERENCE_NONE, None)
        combo.addItem(REFERENCE_PREVIOUS, REFERENCE_PREVIOUS)
        for uid, name, _path, _doc in entries:
            if uid != active or uid == self._reference_choice:
                combo.addItem(name, uid)
        combo.setCurrentIndex(max(combo.findData(self._reference_choice), 0))
        combo.blockSignals(blocked)
        combo.setEnabled(document is not None)

        reference_doc, reference_name, note = None, "", ""
        choice = self._reference_choice
        if document is None or choice is None:
            pass
        elif choice == REFERENCE_PREVIOUS:
            own = next((path for uid, _n, path, _d in entries if uid == active), None)
            own_stem = Path(own).stem if own is not None else None
            picked = sprite_names.previous_frame(
                own_stem,
                [
                    (Path(path).stem, uid)
                    for uid, _n, path, _d in entries
                    if uid != active and path is not None
                ],
            )
            parsed = sprite_names.parse(own_stem)
            if picked is not None:
                reference_name, reference_doc = next(
                    (name, doc) for uid, name, _p, doc in entries if uid == picked
                )
                note = REFERENCE_PREVIOUS_NOTE.format(name=reference_name)
            elif parsed is None:
                note = REFERENCE_NOT_A_SPRITE_NOTE
            else:
                note = REFERENCE_NO_FRAME_NOTE.format(
                    prefix=parsed.prefix, rotation=parsed.rotation
                )
        elif choice == active:
            note = REFERENCE_IS_ACTIVE_NOTE
        else:
            reference_name, reference_doc = next(
                (name, doc) for uid, name, _p, doc in entries if uid == choice
            )
        if reference_doc is not None and reference_doc.offsets is None:
            note = REFERENCE_NO_ORIGIN_NOTE.format(name=reference_name)

        self._reference = Reference(
            reference_doc,
            OffsetsTool.current(reference_doc) if reference_doc is not None else Point(0, 0),
            self.reference_opacity.value() / 100,
            self.reference_tint.isChecked(),
        )
        self.sprite_preview.set_reference(self._reference)
        self.hud_preview.set_reference(self._reference)
        self.reference_note.setText(note)
        self.reference_note.setVisible(bool(note))
        for control in (
            self.reference_opacity_slider,
            self.reference_opacity,
            self.reference_tint,
        ):
            control.setEnabled(reference_doc is not None)

        has_origin = reference_doc is not None and reference_doc.offsets is not None
        self.use_its_offsets.setEnabled(
            has_origin and reference_doc.offsets != document.offsets
        )
        self.use_its_offsets.setToolTip(
            USE_ITS_OFFSETS_NO_ORIGIN_TIP
            if reference_doc is not None and not has_origin
            else USE_ITS_OFFSETS_TIP
        )

    def _on_use_its_offsets(self) -> None:
        """The reference's origin onto the active image, one Set Offsets."""
        reference = self._reference.document
        if reference is not None and reference.offsets is not None:
            self._commit(reference.offsets)

    def _build_context_views(self) -> QWidget:
        """The Sprite/HUD preview stack and the combo that picks between them.

        Both panes are drag surfaces sharing the dialog's one `OffsetsTool`:
        only one is visible at a time, so the two can never be mid-gesture
        together. The Sprite pane moves the origin, the HUD pane moves the
        image on the screen.

        The HUD page carries a note under the pane saying what it shows,
        because a weapon on a 320x200 screen reads as an in-game render and
        this is SLADE's simpler placement, not one.
        """
        holder = QWidget()
        column = QVBoxLayout(holder)
        column.setContentsMargins(0, 0, 0, 0)

        self.view_choice = QComboBox()
        self.view_choice.addItem(SPRITE_VIEW_LABEL)
        self.view_choice.addItem(HUD_VIEW_LABEL)
        self.view_choice.setToolTip("Which context to show the origin in.")
        column.addWidget(self.view_choice)
        column.addWidget(self._build_reference_row())
        self.reference_note = QLabel()
        self.reference_note.setWordWrap(True)
        self.reference_note.hide()
        column.addWidget(self.reference_note)

        self.sprite_preview = SpritePreview(
            self._tool, self._on_drag_preview, self._on_pane_release
        )
        self.sprite_preview.setToolTip(
            "Click to put the origin there, or drag the crosshair to move it."
        )
        self.hud_preview = HudPreview(
            self._tool, self._on_drag_preview, self._on_pane_release
        )
        self.hud_preview.setToolTip(
            "Drag to move the image on the screen. " + HUD_VIEW_NOTE
        )
        self.hud_note = QLabel(HUD_VIEW_NOTE)
        self.hud_note.setWordWrap(True)
        self.hud_page = QWidget()
        hud_column = QVBoxLayout(self.hud_page)
        hud_column.setContentsMargins(0, 0, 0, 0)
        hud_column.addWidget(self.hud_preview, 1)
        hud_column.addWidget(self.hud_note)

        self.views = QStackedWidget()
        self.views.addWidget(self.sprite_preview)
        self.views.addWidget(self.hud_page)
        self.view_choice.currentIndexChanged.connect(self.views.setCurrentIndex)
        column.addWidget(self.views)
        return holder

    # ------------------------------------------------------------------
    # Reading the document
    # ------------------------------------------------------------------

    def refresh_from_document(self) -> None:
        """Re-read the window's document and restate every control from it.

        Safe with nothing open, and never writes: see the module docstring on
        why a refresh that reported edits would loop against the hooks that
        call it.

        The boxes show `OffsetsTool.current`, which is (0, 0) on a file
        carrying no origin, rather than blanking: that is the value ticking
        the checkbox would commit, so showing it is showing what the tick
        would do. They are disabled in that state, so it cannot be mistaken
        for a value the file holds.
        """
        document = self._window.document
        has_offset = document is not None and document.offsets is not None
        at = OffsetsTool.current(document) if document is not None else Point(0, 0)

        blocked = self.has_offset.blockSignals(True)
        self.has_offset.setChecked(has_offset)
        self.has_offset.blockSignals(blocked)
        self.has_offset.setEnabled(document is not None)

        for box, value in ((self.x_box, at.x), (self.y_box, at.y)):
            box.show_value(value)
            box.setEnabled(has_offset)

        # Live whenever a file is open, unticked or not: a preset is one of
        # the three gestures that *gives* an image an origin, alongside
        # ticking the box and dragging on the canvas.
        self.presets.setEnabled(document is not None)
        self.presets.setCurrentIndex(0)
        self._sync_copy_buttons()

        self._note.setVisible(document is None)
        # `at` rather than `document.offsets`: the pane marks where the origin
        # *is*, and a file carrying none is displayed at the default the same
        # way the canvas crosshair is, so the two never disagree on screen.
        self.sprite_preview.set_state(document, at if document is not None else None)
        self.hud_preview.set_state(document, at if document is not None else None)
        self._refresh_reference(document)

    # ------------------------------------------------------------------
    # Writing to it
    # ------------------------------------------------------------------

    def _on_has_offset_toggled(self, checked: bool) -> None:
        """Give the image an origin, or take its `grAb` chunk away.

        Ticking commits the value the boxes are already showing, so the tick
        and the number the user can see agree; unticking commits `None`, which
        is the only control in the program that clears an offset.
        """
        self._commit(Point(self.x_box.value(), self.y_box.value()) if checked else None)

    def _on_value_changed(self, _value: int) -> None:
        """Record the pair, not the box that moved.

        An offset is one document field holding both coordinates, so an edit
        to either is a write of both. Each spin-arrow press is its own undo
        step by design, matching the one-pixel-per-press nudge the canvas
        already offers; `setKeyboardTracking(False)` is what keeps *typing* a
        value to one step rather than one per digit.
        """
        if not self.has_offset.isChecked():
            return
        self._commit(Point(self.x_box.value(), self.y_box.value()))

    def _on_drag_preview(self, point: Point | None) -> None:
        """A drag in progress on either pane, fanned out to every surface
        showing the origin.

        Both panes' own slots first, so a later switch of view shows the same
        value, then the canvas's: `CanvasWidget.
        _shown_offset` returns `None` unless its `_offset_marker` is set,
        which `MainWindow._sync_offset_marker` keeps true for as long as this
        editor is open and visible, so the canvas crosshair has something to
        update even though nothing on the canvas is being dragged. Also
        drives the X/Y boxes live, so the numbers track the drag rather than
        only updating on release.
        """
        self.sprite_preview.set_dragging_at(point)
        self.hud_preview.set_dragging_at(point)
        self._window.canvas.set_offset_preview(point)
        if point is not None:
            self.x_box.show_value(point.x)
            self.y_box.show_value(point.y)

    def _on_pane_release(self) -> None:
        """The tool commits internally and reports nothing back, so this is
        a harmless refresh (`_after_history_change`) even when the release
        recorded nothing, which is the click-on-the-handle-without-moving
        case."""
        self._window.offsets_changed()

    def _commit(self, offsets: Point | None) -> None:
        """Record `offsets` and tell the window, in that order.

        The window has to be told: `set_offsets` moves the document and
        nothing else, so without this the canvas crosshair, the History panel,
        the title bar's modified marker and Undo's own enablement all keep
        describing the state before the edit.
        """
        document = self._window.document
        if document is None:
            return
        if commands.set_offsets(document, offsets, description="Set Offsets"):
            self._window.offsets_changed()

    def showEvent(self, event) -> None:
        """Catch the reference up: hidden refreshes skip it."""
        super().showEvent(event)
        self._refresh_reference(self._window.document)

    def done(self, result: int) -> None:
        """Tell the window on the way out, however the close was reached.

        The window keeps the canvas crosshair up for as long as this is open,
        so dropping it cannot hang off the Close button alone.

        **`done`, not `closeEvent`, and the difference is a real bug rather
        than a preference.** Escape reaches `QDialog.reject`, which hides the
        dialog through `done` and never sends a close event at all, so a
        teardown on `closeEvent` leaves the crosshair up over the tool the
        user was on: measured, Escape returned a window that had been on the
        Brush to the canvas still holding the crosshair. Going the other way
        is safe, because `QDialog.closeEvent` itself calls `reject`, so the
        title bar's X and an explicit `close()` both arrive here too.
        """
        super().done(result)
        self._window.offsets_editor_closed()


__all__ = [
    "COPIED_TEXT",
    "DEFAULT_DIALOG_SIZE",
    "HAS_OFFSET_TEXT",
    "HAS_OFFSET_TIP",
    "HUD_SCREEN_SIZE",
    "HUD_STATUS_BAR_ROWS",
    "HUD_VIEW_LABEL",
    "HUD_VIEW_NOTE",
    "NO_DOCUMENT_TEXT",
    "NOTHING_COPIED_TEXT",
    "OFFSET_LIMIT",
    "PaneTransform",
    "PRESETS",
    "PRESET_BOTTOM_CENTRE",
    "PRESET_CENTRE",
    "PRESET_MONSTER",
    "PRESET_MONSTER_GL",
    "PRESET_PROJECTILE",
    "PRESET_PROMPT",
    "PRESET_TOP_LEFT",
    "PRESET_WEAPON_DOOM",
    "PRESET_WEAPON_FULLSCREEN",
    "PRESET_WEAPON_HERETIC",
    "PRESET_WEAPON_HEXEN",
    "PREVIEW_HEIGHT",
    "PREVIEW_MARGIN",
    "DEFAULT_REFERENCE_OPACITY",
    "REFERENCE_IS_ACTIVE_NOTE",
    "REFERENCE_NO_FRAME_NOTE",
    "REFERENCE_NO_ORIGIN_NOTE",
    "REFERENCE_NONE",
    "REFERENCE_PREVIOUS",
    "Reference",
    "SPRITE_VIEW_LABEL",
    "paint_reference",
    "HudPreview",
    "OffsetsDialog",
    "SpritePreview",
    "preset_offsets",
]
