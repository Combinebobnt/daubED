"""The Layers dock: the layer stack and the operations on it.

**The invariant this panel is written to, and which a headless test enforces:**

    No control reachable here may leave the document in a state where
    `Document.validate()` raises, or where `core.flatten` raises. Concretely:
    opacity and blend-mode controls are **disabled** on an indexed document,
    the blend-mode vocabulary is whatever the compositor actually composites,
    and Add Layer is disabled on a palette with no transparent index.

All three are load-bearing, and all three fail quietly rather than loudly. An
unsupported blend mode raises inside a flatten that runs inside a Qt `paint()`,
where a Python exception prints a traceback to stderr instead of surfacing as
an error anyone sees. An indexed document ignores layer opacity by design while
refusing to *save* with one set, so an opacity slider live on an indexed
image would change nothing on screen and quietly render the file unsaveable,
with the failure landing much later in code nobody was editing. And a blank
indexed layer filled with index 0 rather than the palette's transparent index
paints over the whole document while validating and saving perfectly happily.

**Add, Duplicate and Delete ship before undo does, and Merge Down does not.**
What makes that safe is that this build has no Save: nothing they destroy
reaches the disk, and reopening the file restores it. Merge Down is the
exception because its result is a new buffer rather than a rearrangement of
existing ones, so there is no undoing it by hand either.

**Display order is the reverse of model order.** The model stores layers
bottom-first; every editor shows the top layer at the top of the list. The
reversal lives here, in the view, because the model's order is what the
compositor and the file format both use.

**Thumbnails show each layer's own content, not its share of the composite.**
A hidden or zero-opacity layer still shows what it holds. Each is rendered by
sampling the layer down to about twice the box before expanding any colour,
so the cost is the box's area whatever the canvas size, and there is no
canvas-sized transient on the undo path. The cache lives on the panel, keyed
by layer uid, because the list is cleared on every rebuild and every undo
rebuilds it; its key is the layer's revision, the palette's hash (a palette
edit bumps no layer's revision), the pixel kind, the box and the list's
device pixel ratio. A rebuild is therefore a cache hit for every layer that
did not change. Each icon is built at that ratio, so a HiDPI screen shows it
crisp rather than a 1x pixmap scaled up, and a screen change re-syncs.

**Thumbnails update when a stroke is committed, not per mouse-move.** The
window calls `sync_thumbnails` from the same refresh that updates the
document strip, which rewrites icons in place without rebuilding the rows.
Size 0 means Off: no icons, and the rows are the height they were before
thumbnails existed.

**Rendering is held to a small time budget per event-loop turn.** A cold
rebuild (switching to a document with many large layers, a size change) would
otherwise stall one turn for longer than a frame, so whatever does not fit
renders on later turns from a zero-interval timer, the rows on screen first.
The first miss always renders at once, so a stroke or an undo that changes
one layer never waits, unless a batch is already pending: then every pass
before the next tick renders nothing new, because the window can run two
passes in one turn (an undo rebuilds the rows, then its title refresh syncs
them) and each would otherwise spend a whole budget. A pending row keeps the
picture its layer last had, old colours or old size for a few frames; only a
row with no picture yet (a document just opened or switched to) shows a
placeholder, the size the thumbnail will be so the row does not move when it
lands.

**Several layers can be selected, and the active one is always among them.**
Ctrl+click toggles a row in or out without changing the active layer,
Shift+click selects the range from the active row, Ctrl+Shift+click adds that
range, and a plain click collapses the selection to the row clicked: the
document strip's rules. Who is selected lives in a `LayerSelection`, not in
Qt's selection model, which only displays it: Qt's own extended selection
moves the current row on a Ctrl+click, which would let a toggle leave the
active layer outside its own selection. A modified press therefore owns its
whole gesture, because with the button held Qt moves the current row to
whatever the pointer crosses, so a Ctrl+click with a pixel of jitter would
otherwise change the active layer.

Visibility, lock, opacity, blend, Delete, Duplicate, Raise and Lower act on
every selected layer as one undo step; a checkbox or padlock click on a
selected row applies that row's new state to the whole selection, and on any
other row to that row alone. Merge Down and Rename stay single-layer. While
several are selected the active row wears an inset frame, so it can be told
from the rest; a selection of one looks exactly as it always did.
"""

from __future__ import annotations

import math
from contextlib import contextmanager

from PyQt5.QtCore import (
    QEvent,
    QItemSelection,
    QItemSelectionModel,
    QPoint,
    QRect,
    QSize,
    Qt,
    QTimer,
    pyqtSignal,
)
from PyQt5.QtGui import QFontMetricsF, QIcon, QImage, QPainter, QPalette, QPixmap
from PyQt5.QtWidgets import (
    QAbstractItemView,
    QAbstractSpinBox,
    QApplication,
    QComboBox,
    QDockWidget,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QToolButton,
    QToolTip,
    QVBoxLayout,
    QWidget,
)

from daubed.core.frames import frame_position, frame_sequence, frame_step
from daubed.core.history import GroupItem, commands
from daubed.core.layer import (
    BLEND_MODE_GROUPS,
    SUPPORTED_BLEND_MODES,  # noqa: F401, the panel's name for it predates core's
    FrameInfo,
    PixelKind,
    blend_mode_label,
)
from daubed.core.layer_merge import MergeRefused, merge_refusal
from daubed.core.layer_selection import LayerSelection
from daubed.core.layer_tree import MAX_GROUP_DEPTH, active_group, ancestors, display_rows, span
from daubed.io.gif_doc import DEFAULT_DELAY_MS
from daubed.render.layer_thumbnail import (
    LayerThumbnailCache,
    device_box,
    thumbnail_size,
)
from daubed.ui import icons
from daubed.ui.return_claim import claim_return

#: Restored layouts are matched by object name, so this is not cosmetic: change
#: it and every saved layout silently loses this dock.
LAYERS_PANEL_OBJECT_NAME = "LayersPanel"

#: Requested width, in font heights so it travels across DPIs. 14.75 is about
#: 280px at a font height of 19.
#:
#: **Raised from 13.5 to 14.75 for the padlock (2026-09-29).** Each row's lock
#: slot (`lock_slot`, a small icon plus its margins, 22px) comes out of the
#: name, so at 13.5 a 64px thumbnail left room for only about 11 characters.
#: 14.75 brings the 14-character name below back, and costs the canvas about
#: 23px at the default window.
#:
#: **Raised from 7.5 to 13.5 for layer thumbnails (2026-09-22).** A row costs
#: about 40px before its thumbnail (checkbox, list frame, dock margins) plus
#: the thumbnail and 14px of spacing, and the list's scroll bar takes about
#: 16px more once it overflows, which at the default window height is from
#: the third 64px row. At the old 169px a 64px thumbnail left the name 59px.
#: 13.5 fits a 64px thumbnail beside a 14-character name ("Shadow outline",
#: 123px) with the scroll bar showing, with a few pixels to spare (before the
#: padlock slot, see above); 12.5
#: measured 114px there. The history below is from when the goal was the
#: narrowest dock possible.
#:
#: Started at 11.5 (338px at the reference screenshot's font height) and was
#: cut on sight: that figure came from a reference whose panels *float* over
#: the canvas and can afford to be generous, and a docked column of
#: checkbox-and-name rows does not need anything like it.
#:
#: **This is a request, and Qt floors it at 192px** (at a font height of 18).
#: The history is worth keeping, because the width constant was never what
#: was wrong:
#:
#: - 379px, four `QPushButton`s in one row. Buttons side by side floor the
#:   whole dock at the sum of their minimums, and a push button reserves ~80px
#:   for any one-word label.
#: - 211px two-by-two, 184px stacked one per row.
#: - 164px once every button became a `QToolButton`, which asks for 59px and
#:   shrinks to its text.
#:
#: What sets the remaining floor is honest content: the form's label column
#: beside its fields, and the widest row of buttons. Wrapping the form so
#: labels sit above their fields reaches 147px, measured. Rejected because it
#: costs 45px of height, and this dock is destined to share its column with
#: History.
#:
#: Twelve blend modes were added without moving any of this, but not for free:
#: the combo's minimum is its longest item, which took the dock to 214px until
#: `setMinimumContentsLength` capped it.
#:
#: - **162px, and icons on the buttons did not move it.** Measured 2026-09-18,
#:   as an A/B in separate processes (an in-process restyle reuses a cached
#:   layout hint and reports no change either way, which is the same answer
#:   for the wrong reason). Raise, Lower and Merge Down became icon-only and
#:   the dock's `minimumSizeHint().width()` stayed at exactly 162, against a
#:   request of 135. Iconising Add, Duplicate and Delete as well moves it no
#:   further.
#:
#:   The reason is that two independent things are tied at 144px: the
#:   Add-and-Duplicate button row, and the `QFormLayout`, whose label column
#:   is set by "Opacity" (58px) and whose field column is set by the Blend
#:   combo (80px). Shrinking either one alone leaves the other holding the
#:   floor, so buttons cannot reach 135 however small they get. The form is
#:   the part that has to give, and the two options for it (a shorter label
#:   column, or the label-above-field wrapping already rejected on height)
#:   are both decisions rather than tuning.
#: - **192px on purpose, for list height (2026-09-26).** Once the dock was
#:   requested at 13.5 font heights, the short rows the old floor forced were
#:   costing the list most of its height: the controls under it took 209px on
#:   a truecolour image and 277px on an indexed one at the default window. All
#:   six stack buttons became icons in one row, and Opacity, its slider and
#:   the Blend combo share another, which brought those to 70px and 94px. The
#:   six-icon row (174px: six 24px buttons and their spacing) plus the 18px
#:   of body margins now sets the floor, with the Opacity row (165px) just
#:   under it; both sit well inside the request.
DEFAULT_WIDTH_IN_FONT_HEIGHTS = 14.75

#: The thumbnail side, in pixels, and 0 for Off. Capped at 64 because the dock's
#: default width is sized to fit a 64px thumbnail beside a readable name; the
#: name elides rather than widening the dock.
DEFAULT_THUMBNAIL_BOX = 64
MIN_THUMBNAIL_BOX = 16
MAX_THUMBNAIL_BOX = 64
THUMBNAILS_OFF = 0

#: Thumbnail rendering per event-loop turn, in ms: half a 60 Hz frame less one
#: render of the slowest measured layer (about 2.4 ms, truecolour at 2x box 64).
THUMBNAIL_TICK_BUDGET_MS = 5

#: The frame row's delay range, in ms. GIF stores delays in 10 ms units, hence
#: the step; 65530 is the largest multiple of 10 its 16-bit field can hold.
MIN_FRAME_DELAY_MS = 10
MAX_FRAME_DELAY_MS = 65530
FRAME_DELAY_STEP_MS = 10
FRAME_DELAY_TIP = (
    "How long this frame shows, in milliseconds. GIF stores delays in steps "
    "of 10 ms, so any other value is rounded when saved as GIF."
)
SKIPPED_FRAME_LABEL = "skipped"
SKIPPED_FRAME_TIP = (
    "This layer is hidden, so it is a skipped frame: it stays in the image "
    "but is left out when the animation is saved."
)
#: The widest position the frame label always shows whole: up to 99 frames.
#: A longer one elides, and its tooltip still says "Frame N of M".
WIDEST_FRAME_POSITION = "99 / 99"

#: Why opacity and blend are greyed on an indexed image: the tooltip on both
#: controls and on the note, whose own face shows `INDEXED_NOTE`, one line.
INDEXED_BLEND_REASON = (
    "An indexed image does not blend: the topmost non-transparent "
    "index wins. Convert to truecolour to use opacity and blend modes."
)
INDEXED_NOTE = "Indexed image: no blending."

#: Where each row keeps its layer's uid and the key of the image its icon
#: shows, so an in-place sync can find the row and skip an unchanged icon.
_UID_ROLE = Qt.UserRole
_IMAGE_KEY_ROLE = Qt.UserRole + 1
#: The first element of the image key a placeholder row carries instead of a
#: `cacheKey`, so a later pass knows to replace it and Off still clears it.
_PLACEHOLDER = "placeholder"
#: Whether the row's layer is locked, which is what its padlock draws.
_LOCKED_ROLE = Qt.UserRole + 2
_DEPTH_ROLE = Qt.UserRole + 3
_GROUP_ROLE = Qt.UserRole + 4
_COLLAPSED_ROLE = Qt.UserRole + 5

#: `QEvent::ScreenChangeInternal`, which PyQt5 does not name. Qt sends it to a
#: window's widgets, children included, when the window moves to another
#: screen, which is when the device pixel ratio can change.
_SCREEN_CHANGE_EVENT = QEvent.Type(216)

#: The padlock's tooltips, one per state, each saying what a click does.
LOCKED_TIP = "Locked: tools cannot change this layer. Click to unlock."
UNLOCKED_TIP = "Click to lock this layer so tools cannot change it."
#: Space either side of the padlock inside its slot, in pixels.
LOCK_SLOT_MARGIN = 3

#: The stack buttons' status tips, one layer and several. The tooltip of an
#: icon-only button carries the same text after its name.
RAISE_TIP = "Move the selected layer up the stack."
RAISE_MANY_TIP = "Move the {count} selected layers up the stack."
LOWER_TIP = "Move the selected layer down the stack."
LOWER_MANY_TIP = "Move the {count} selected layers down the stack."
DUPLICATE_TIP = "Copy the selected layer, contents and all."
DUPLICATE_MANY_TIP = "Copy the {count} selected layers, contents and all."
DELETE_TIP = "Remove the selected layer."
DELETE_MANY_TIP = "Remove the {count} selected layers."
#: Delete while every layer is selected, which it greys for.
DELETE_ALL_TIP = "Keep at least one layer: deselect one to delete the rest."
MERGE_TIP = "Composite the selected layer onto the one below it."
MERGE_MANY_TIP = "Merge the {count} selected layers into one, in the top one's place."
#: The Merge Layer Down menu row while several layers are selected, which it
#: greys for. The panel's Merge button merges the selection instead.
MERGE_ONE_ONLY_TIP = "Merge Down works on one layer: Merge Selected Layers merges several."
#: Merge Selected Layers with one layer selected, which it greys for.
MERGE_SELECTED_ONE_TIP = "Select two or more layers to merge them."
MERGE_GROUP_TIP = "Select layers, not layer groups, to merge them."
GROUP_TIP = "Make a layer group from the selection."
GROUP_DEPTH_TIP = f"Layer groups can nest at most {MAX_GROUP_DEPTH} levels deep."
UNGROUP_TIP = "Remove the selected layer group, keeping its contents."
UNGROUP_REFUSAL = "Select a layer group to ungroup it."

#: The inset frame the active row wears while several rows are selected, in
#: logical pixels, inside the row so it never touches a neighbour.
ACTIVE_FRAME_WIDTH = 2

#: How a modified press on a row changes the selection: Ctrl, Shift, both.
SELECT_TOGGLE = "toggle"
SELECT_RANGE = "range"
SELECT_RANGE_ADD = "range-add"


@contextmanager
def merge_wait_cursor():
    """A wait cursor around a merge's checks: the rounding check can take a
    second or more on a large canvas. Never around a message box."""
    QApplication.setOverrideCursor(Qt.WaitCursor)
    try:
        yield
    finally:
        QApplication.restoreOverrideCursor()


def lock_slot(rect: QRect, style: QStyle, widget: QWidget | None = None) -> QRect:
    """The padlock's slot: a small-icon-wide strip at the right edge of a row.

    One function for painting, clicking and the tooltip alike, so the three
    cannot disagree about where the padlock is.
    """
    width = style.pixelMetric(QStyle.PM_SmallIconSize, None, widget) + 2 * LOCK_SLOT_MARGIN
    return QRect(rect.right() - width + 1, rect.top(), width, rect.height())


def normalise_thumbnail_box(box: int) -> int:
    """0 stays Off; anything else is clamped to `MIN_`/`MAX_THUMBNAIL_BOX`."""
    box = int(box)
    if box <= THUMBNAILS_OFF:
        return THUMBNAILS_OFF
    return max(MIN_THUMBNAIL_BOX, min(MAX_THUMBNAIL_BOX, box))


def _whole_logical_side(side: int, ratio: float, cap: int) -> int:
    """`side` device pixels padded up to a whole number of logical pixels,
    if that exists within `cap`; otherwise `side` unchanged."""
    padded = math.ceil(side / ratio - 1e-9) * ratio
    if abs(padded - round(padded)) > 1e-6 or round(padded) > cap:
        return side
    return round(padded)


def _thumbnail_pixmap(image, base) -> QPixmap:
    """`image` over `base`, the same device pixels and the same ratio.

    An explicit device-pixel rect, because `drawImage` at a point draws a
    tagged image at its logical size, a fraction of this untagged pixmap. The
    tag goes on afterwards, so the copy never passes through a scaling
    transform.

    Each side is padded, transparent, to a whole number of logical pixels: at
    2x a 64x51 image is 25.5 logical pixels tall, and the style stretches it
    into a whole-pixel rect. Never past the long side, which is the box.
    """
    ratio = image.devicePixelRatio()
    cap = max(image.width(), image.height())
    pixmap = QPixmap(
        _whole_logical_side(image.width(), ratio, cap),
        _whole_logical_side(image.height(), ratio, cap),
    )
    pixmap.fill(Qt.transparent)
    painter = QPainter(pixmap)
    target = QRect(QPoint(0, 0), image.size())
    painter.fillRect(target, base)
    painter.drawImage(target, image)
    painter.end()
    pixmap.setDevicePixelRatio(ratio)
    return pixmap


def _thumbnail_icon(image, base) -> QIcon:
    """`image` painted over the list's base colour, the same for every state.

    Over the base rather than a checkerboard, matching the document strip, so
    a transparent area reads as the list background. The backdrop is filled
    here, not in the cache, so a theme switch needs no re-render. The pixmap
    is also registered as the Selected one, or the style would tint the
    layer's colours with the highlight on the current row.
    """
    pixmap = _thumbnail_pixmap(image, base)
    icon = QIcon()
    icon.addPixmap(pixmap, QIcon.Normal)
    icon.addPixmap(pixmap, QIcon.Selected)
    return icon


def _placeholder_icon(size: tuple[int, int], ratio: float, base, mid) -> QIcon:
    """A row's stand-in while its thumbnail is pending: the list's base colour
    with a one-logical-pixel `mid` outline, `size` device pixels at `ratio`.

    The size is the real thumbnail's, padded the same way, because the row is
    as tall as its icon: a box-square stand-in on a wide canvas would make the
    row shrink when the thumbnail replaced it.
    """
    width, height = size
    if width == 0 or height == 0:
        return QIcon()
    image = QImage(width, height, QImage.Format_ARGB32_Premultiplied)
    image.fill(Qt.transparent)
    # Drawn in device pixels before the tag goes on, so the line stays crisp.
    line = max(1, round(ratio))
    painter = QPainter(image)
    for strip in (
        QRect(0, 0, width, line),
        QRect(0, height - line, width, line),
        QRect(0, 0, line, height),
        QRect(width - line, 0, line, height),
    ):
        painter.fillRect(strip, mid)
    painter.end()
    image.setDevicePixelRatio(ratio)
    return _thumbnail_icon(image, base)


class _LayerRowDelegate(QStyledItemDelegate):
    """Rows as tall as they need, never wider than the list, each ending in a
    padlock that locks or unlocks its layer.

    A list widens each row to the viewport but never narrows one below its
    own size hint, so a long name made the list scroll sideways and clipped
    mid-glyph instead of eliding. With no width asked for, the viewport sets
    it, and the name elides inside it. The dock was never widened either way.

    **The padlock costs the name width, never the dock's.** It sits in a
    fixed slot at the row's right edge (`lock_slot`), and the name is drawn in
    what is left, so it elides before the glyph. The size hint still asks for
    no width at all. Every row shows one: a faint open padlock when unlocked,
    a full-ink closed one when locked, so the control can be found without
    hovering.

    **A click in the slot is the checkbox's shape exactly**: the press and a
    double-click are consumed there and the release toggles, so it never makes
    the row current and a double-click never opens the rename editor.

    **The row `framed` names wears an inset frame**, `ACTIVE_FRAME_WIDTH` wide
    in the highlighted-text colour: the active row while several are
    selected, which all share the one highlight otherwise. Drawn inside the
    row's own rect so it reads against the highlight and never touches a
    neighbour.
    """

    def __init__(self, parent, on_lock_clicked, framed=lambda _uid: False) -> None:
        super().__init__(parent)
        self._on_lock_clicked = on_lock_clicked
        self._framed = framed

    def sizeHint(self, option, index):
        return QSize(0, super().sizeHint(option, index).height())

    def createEditor(self, parent, option, index):
        # Return lands the rename rather than the window's Commit and Deselect.
        return claim_return(super().createEditor(parent, option, index))

    @staticmethod
    def _style(option) -> QStyle:
        widget = option.widget
        return widget.style() if widget is not None else QApplication.style()

    def _indent(self, option, index) -> int:
        depth = index.data(_DEPTH_ROLE)
        if depth is None:
            return 0
        style = self._style(option)
        step = style.pixelMetric(QStyle.PM_TreeViewIndentation, option, option.widget)
        return (depth + 1) * step

    def _content(self, option, index):
        content = QStyleOptionViewItem(option)
        slot = lock_slot(option.rect, self._style(option), option.widget)
        content.rect = option.rect.adjusted(self._indent(option, index), 0, -slot.width(), 0)
        return content

    def disclosure(self, option, index) -> QRect:
        if not index.data(_GROUP_ROLE):
            return QRect()
        style = self._style(option)
        step = style.pixelMetric(QStyle.PM_TreeViewIndentation, option, option.widget)
        return QRect(option.rect.left() + self._indent(option, index) - step,
                     option.rect.top(), step, option.rect.height())

    def updateEditorGeometry(self, editor, option, index) -> None:
        shifted = QStyleOptionViewItem(option)
        shifted.rect.adjust(self._indent(option, index), 0, 0, 0)
        super().updateEditorGeometry(editor, shifted, index)

    def paint(self, painter, option, index) -> None:
        style = self._style(option)
        slot = lock_slot(option.rect, style, option.widget)
        # The background over the full row first, so a selected row's
        # highlight runs on under the padlock rather than stopping at the name.
        full = QStyleOptionViewItem(option)
        self.initStyleOption(full, index)
        style.drawPrimitive(QStyle.PE_PanelItemViewItem, full, painter, option.widget)
        super().paint(painter, self._content(option, index), index)
        if index.data(_GROUP_ROLE):
            arrow = QStyleOptionViewItem(option)
            arrow.rect = self.disclosure(option, index)
            arrow.state |= QStyle.State_Children
            if not index.data(_COLLAPSED_ROLE):
                arrow.state |= QStyle.State_Open
            style.drawPrimitive(QStyle.PE_IndicatorBranch, arrow, painter, option.widget)

        locked = bool(index.data(_LOCKED_ROLE))
        role = QPalette.Highlight if option.state & QStyle.State_Selected else QPalette.Base
        icon = icons.provider().surface_icon("layer-lock" if locked else "layer-unlock",
                                             option.palette.color(role),
                                             ink=option.palette.buttonText().color())
        if not icon.isNull():
            side = style.pixelMetric(QStyle.PM_SmallIconSize, None, option.widget)
            target = QRect(0, 0, side, side)
            target.moveCenter(slot.center())
            icon.paint(
                painter, target, Qt.AlignCenter, QIcon.Normal if locked else QIcon.Disabled
            )
        if self._framed(index.data(_UID_ROLE)):
            self._paint_frame(painter, option)

    @staticmethod
    def _paint_frame(painter, option) -> None:
        if not option.state & QStyle.State_Enabled:
            group = QPalette.Disabled
        elif option.state & QStyle.State_Active:
            group = QPalette.Active
        else:
            group = QPalette.Inactive
        colour = option.palette.color(group, QPalette.HighlightedText)
        rect, line = option.rect, ACTIVE_FRAME_WIDTH
        painter.save()
        painter.setClipRect(rect)
        for strip in (
            QRect(rect.left(), rect.top(), rect.width(), line),
            QRect(rect.left(), rect.bottom() - line + 1, rect.width(), line),
            QRect(rect.left(), rect.top(), line, rect.height()),
            QRect(rect.right() - line + 1, rect.top(), line, rect.height()),
        ):
            painter.fillRect(strip, colour)
        painter.restore()

    def on_checkbox(self, option, index, pos) -> bool:
        """Whether `pos` is on the row's visibility checkbox, found as the
        base class finds it when it decides a click toggles the check."""
        full = self._content(option, index)
        self.initStyleOption(full, index)
        if not full.features & QStyleOptionViewItem.HasCheckIndicator:
            return False
        style = self._style(option)
        return style.subElementRect(
            QStyle.SE_ItemViewItemCheckIndicator, full, option.widget
        ).contains(pos)

    def on_padlock(self, option, pos) -> bool:
        return lock_slot(option.rect, self._style(option), option.widget).contains(pos)

    def editorEvent(self, event, model, option, index) -> bool:
        if event.type() in (
            QEvent.MouseButtonPress,
            QEvent.MouseButtonRelease,
            QEvent.MouseButtonDblClick,
        ):
            slot = lock_slot(option.rect, self._style(option), option.widget)
            if event.button() == Qt.LeftButton and slot.contains(event.pos()):
                if event.type() == QEvent.MouseButtonRelease:
                    self._on_lock_clicked(index.data(_UID_ROLE))
                return True
        return super().editorEvent(event, model, self._content(option, index), index)

    def helpEvent(self, event, view, option, index) -> bool:
        if event.type() == QEvent.ToolTip and self.disclosure(option, index).contains(event.pos()):
            verb = "Expand" if index.data(_COLLAPSED_ROLE) else "Collapse"
            QToolTip.showText(event.globalPos(), f"{verb} this layer group.", view)
            return True
        if (
            event.type() == QEvent.ToolTip
            and index.isValid()
            and lock_slot(option.rect, self._style(option), option.widget).contains(
                event.pos()
            )
        ):
            tip = LOCKED_TIP if index.data(_LOCKED_ROLE) else UNLOCKED_TIP
            if index.data(_GROUP_ROLE):
                tip = tip.replace("this layer", "this layer group's contents")
            QToolTip.showText(event.globalPos(), tip, view)
            return True
        return super().helpEvent(event, view, option, index)


class _CurrentRowKeepingList(QListWidget):
    """A list that keeps its current row in view when its viewport shrinks,
    if that row was in view before.

    Anything that takes height from the list after it has scrolled to the
    current row leaves the scroll position stale: the indexed note appears
    after the rebuild, a dock edge can be dragged, a row can appear beneath.
    Handling it here, on every resize, covers all of them without each caller
    having to scroll once the layout has settled.

    A row the user scrolled out of view on purpose stays out of view: only a
    row that was showing before the resize is brought back, so a resize never
    drags the list away from where it was deliberately put.

    **Qt's selection here is a display the panel writes, never an input.**
    `selectionCommand` answers NoUpdate to every event and `selectAll` does
    nothing, so no click, drag, key or rubber band changes which rows are
    selected; the panel decides, from the signals below, and writes the
    result back. A plain press-drag still moves the current row, as before.

    **A Ctrl or Shift press on a row owns the gesture up to its release.**
    Not passing it to the base class is not enough: with the button held the
    base class's move handler sets the current row to the one under the
    pointer whatever `selectionCommand` says, so a Ctrl+click with a pixel of
    jitter would change the active layer. The move and the release are
    swallowed, and a modified double-click is one more modified press, so it
    opens no rename editor. A press on the checkbox or the padlock goes to
    the base class whatever the modifiers: those already never move the
    current row.
    """

    #: A Ctrl, Shift or Ctrl+Shift press on the row whose layer has this uid:
    #: `SELECT_TOGGLE`, `SELECT_RANGE` or `SELECT_RANGE_ADD`.
    selectRequested = pyqtSignal(int, str)
    #: A plain press on a row, after the base class has made it current.
    plainPressed = pyqtSignal(int)
    disclosurePressed = pyqtSignal(int)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._modified_press = False

    def selectionCommand(self, index, event=None):
        return QItemSelectionModel.NoUpdate

    def selectAll(self) -> None:
        pass

    def _press_target(self, event):
        """The row under a left press and whether it landed on a row control
        (checkbox or padlock); (None, False) off any row."""
        if event.button() != Qt.LeftButton:
            return None, False
        index = self.indexAt(event.pos())
        if not index.isValid():
            return None, False
        option = self.viewOptions()
        option.rect = self.visualRect(index)
        delegate = self.itemDelegate()
        on_control = delegate.on_checkbox(option, index, event.pos()) or (
            delegate.on_padlock(option, event.pos())
        )
        return index, on_control

    @staticmethod
    def _select_mode(event) -> str | None:
        ctrl = bool(event.modifiers() & Qt.ControlModifier)
        shift = bool(event.modifiers() & Qt.ShiftModifier)
        if ctrl and shift:
            return SELECT_RANGE_ADD
        if shift:
            return SELECT_RANGE
        if ctrl:
            return SELECT_TOGGLE
        return None

    def _modified_row_press(self, event) -> bool:
        """Take a modified press on a row away from the base class; False
        when it is not one."""
        index, on_control = self._press_target(event)
        mode = self._select_mode(event)
        if index is None or on_control or mode is None:
            return False
        self._modified_press = True
        event.accept()
        self.selectRequested.emit(index.data(_UID_ROLE), mode)
        return True

    def _disclosure_press(self, event, *, toggle: bool) -> bool:
        if event.button() != Qt.LeftButton:
            return False
        index = self.indexAt(event.pos())
        option = self.viewOptions()
        option.rect = self.visualRect(index)
        if not self.itemDelegate().disclosure(option, index).contains(event.pos()):
            return False
        self._modified_press = True
        event.accept()
        if toggle:
            self.disclosurePressed.emit(index.data(_UID_ROLE))
        return True

    def mousePressEvent(self, event) -> None:
        # A new press ends any modified gesture whose release never arrived.
        self._modified_press = False
        if self._disclosure_press(event, toggle=True) or self._modified_row_press(event):
            return
        index, on_control = self._press_target(event)
        super().mousePressEvent(event)
        if index is not None and not on_control:
            self.plainPressed.emit(index.data(_UID_ROLE))

    def mouseDoubleClickEvent(self, event) -> None:
        if self._disclosure_press(event, toggle=False) or self._modified_row_press(event):
            return
        super().mouseDoubleClickEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._modified_press:
            if event.buttons() & Qt.LeftButton:
                event.accept()
                return
            # The release went elsewhere (a popup, a lost grab): stop owning.
            self._modified_press = False
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if self._modified_press and event.button() == Qt.LeftButton:
            self._modified_press = False
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def resizeEvent(self, event) -> None:
        # After the base class, which sets the scroll range for the new height.
        super().resizeEvent(event)
        item = self.currentItem()
        if item is None or not event.oldSize().isValid():
            return
        rect = self.visualItemRect(item)
        before = QRect(QPoint(0, 0), event.oldSize())
        if before.contains(rect) and not self.viewport().rect().contains(rect):
            self.scrollToItem(item)


class _ElidedLabel(QLabel):
    """A label whose minimum width is reserved for a fixed set of strings, and
    which elides anything wider to the width it is given.

    The reservation is constant text, never `self.text()`, so the row's floor
    does not move as the frame changes. Elided at paint time, never by writing
    the shortened text back: a label whose text follows its own width is a
    layout reading back its own output.
    """

    def __init__(self, reserve: tuple[str, ...] = ()) -> None:
        super().__init__()
        self._reserve = reserve

    def minimumSizeHint(self) -> QSize:
        # Measured per call, so a theme's font change moves it. Float advance,
        # rounded up: the integer one is short and "skipped" elided at it.
        metrics = QFontMetricsF(self.font(), self)
        width = max(metrics.horizontalAdvance(text) for text in (*self._reserve, "…"))
        return QSize(math.ceil(width), super().minimumSizeHint().height())

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        rect = self.contentsRect()
        text = self.fontMetrics().elidedText(self.text(), Qt.ElideRight, rect.width())
        self.style().drawItemText(
            painter, rect, int(self.alignment()), self.palette(), self.isEnabled(),
            text, self.foregroundRole(),
        )
        painter.end()


def _set_button_icon(button, name):
    palette = button.palette()
    # Store enabled artwork even when building the button while it is disabled.
    if palette.currentColorGroup() == QPalette.Disabled:
        palette.setCurrentColorGroup(QPalette.Active)
    button.setIcon(icons.provider().surface_icon(name, palette.button().color(),
                                                ink=palette.buttonText().color()))


def _compact_button(
    text: str, icon_name: str | None = None, status_tip: str = ""
) -> QToolButton:
    """A button that shrinks to its label, or to its icon.

    `QPushButton` reserves about 80px for any one-word label, and buttons side
    by side floor the width of the dock containing them, which is what made
    this panel far wider than a column of checkbox-and-name rows needs to be.
    A `QToolButton` shrinks to its text; naming an icon shrinks it further, to
    a square, which is the only remaining route to the width this dock asks
    for.

    **An icon-only button's label moves into the tooltip, never out of the
    program.** The text is still set on the button, so the keyboard-accessible
    name and anything reading `text()` are unchanged; only the face is
    different. Without the label in the tooltip, a user who cannot place the
    glyph has nothing to look the command up by.
    """
    button = QToolButton()
    button.setText(text)
    if status_tip:
        button.setStatusTip(status_tip)
    if icon_name is None:
        button.setToolButtonStyle(Qt.ToolButtonTextOnly)
    else:
        _set_button_icon(button, icon_name)
        button.setToolButtonStyle(Qt.ToolButtonIconOnly)
        button.setToolTip(f"{text}. {status_tip}" if status_tip else text)
    button.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
    return button


def _set_tip(button: QToolButton, status_tip: str) -> None:
    """Change an icon-only `_compact_button`'s status tip, and the tooltip
    that repeats it after the button's name."""
    button.setStatusTip(status_tip)
    button.setToolTip(f"{button.text()}. {status_tip}")


class LayersPanel(QDockWidget):
    """The layer stack. Receives a document; never loads or owns one."""

    #: Something about the document changed and the canvas needs recompositing.
    document_changed = pyqtSignal()
    #: An edit is about to remove, merge or copy a layer. The window, not this
    #: panel, decides what that means (`canvas.commit_tool`): this panel has
    #: no canvas.
    commit_requested = pyqtSignal()
    #: The user picked another row. Nothing about the document changed, but
    #: Frame View shows the active layer, so the canvas has to repaint.
    active_layer_changed = pyqtSignal()
    #: The frame row's Onion button was toggled. The window owns the state.
    onion_toggled = pyqtSignal(bool)
    #: The frame row's Play button was toggled. The window owns playback.
    play_toggled = pyqtSignal(bool)
    #: Which layers are selected changed (`selected_indices`). Emitted after
    #: the rows and the buttons already show it.
    layer_selection_changed = pyqtSignal()
    status_message_requested = pyqtSignal(str)

    def __init__(self, parent=None, box: int = DEFAULT_THUMBNAIL_BOX) -> None:
        super().__init__("Layers", parent)
        self.setObjectName(LAYERS_PANEL_OBJECT_NAME)

        self._document = None
        self._rows = []
        self._row_by_uid: dict[int, int] = {}
        self._shown_active = None
        # Guards the model-to-view rebuild against the view's own change
        # signals. Without it, populating the list looks exactly like a user
        # ticking every checkbox in turn.
        self._rebuilding = False
        #: The undo item an Opacity slider drag is merging into, so one drag
        #: is one undo step. None outside a drag and before its first change.
        self._opacity_gesture = None
        self._frame_view = False
        #: The layer the delay spin was last synced to, and whether the user
        #: has moved it since. `editingFinished` also fires on a bare focus-out.
        self._delay_uid: int | None = None
        self._delay_dirty = False
        self._thumbnails = LayerThumbnailCache()
        self._thumbnail_box = normalise_thumbnail_box(box)
        # Renders what a budgeted pass left over. Restarting it is the
        # coalescing, and it carries no state: each tick re-reads the panel.
        self._thumb_timer = QTimer(self)
        self._thumb_timer.setSingleShot(True)
        self._thumb_timer.setInterval(0)
        self._thumb_timer.timeout.connect(self._render_deferred_thumbnails)
        # Docking or floating can change the screen without a screen-change event.
        self.topLevelChanged.connect(self._resync_for_screen)

        #: Which layers beside the active one are selected. Panel state: not
        #: saved, not undoable, dropped on switching documents.
        self._selection = LayerSelection()
        #: The `(document, member uids)` last announced through
        #: `layer_selection_changed`, so a rebuild that changes nothing is quiet.
        #: None until the first announcement; `(None, ())` with nothing open.
        self._published: tuple | None = None
        #: The uid whose row wears the inset frame: the active layer's while
        #: several are selected, else None.
        self._framed_uid: int | None = None

        self.list = _CurrentRowKeepingList()
        # Extended so several rows can paint selected; the list never changes
        # which rows those are itself, see `_CurrentRowKeepingList`.
        self.list.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.list.setEditTriggers(QAbstractItemView.DoubleClicked)
        self.list.setItemDelegate(
            _LayerRowDelegate(
                self.list, self._toggle_lock, lambda uid: uid == self._framed_uid
            )
        )
        # Whatever the style chose, kept so Off can put it back exactly.
        self._default_icon_size = self.list.iconSize()
        self._apply_icon_size()
        self.list.itemChanged.connect(self._on_item_changed)
        self.list.currentRowChanged.connect(self._on_row_selected)
        self.list.selectRequested.connect(self._on_select_requested)
        self.list.plainPressed.connect(self._on_plain_press)
        self.list.disclosurePressed.connect(self._toggle_collapsed)

        # All stack buttons are icon-only `QToolButton`s sharing one row,
        # which frees list height; `DEFAULT_WIDTH_IN_FONT_HEIGHTS` has the widths.
        self.raise_button = _compact_button("Raise", "layer-raise", RAISE_TIP)
        self.raise_button.clicked.connect(self.raise_layer)
        self.lower_button = _compact_button("Lower", "layer-lower", LOWER_TIP)
        self.lower_button.clicked.connect(self.lower_layer)

        self.add_button = _compact_button(
            "Add", "layer-add", "Add a new empty layer above the selected one."
        )
        self.add_button.clicked.connect(self.add_layer)
        self.group_button = _compact_button("Group")
        self.group_button.setIcon(self.style().standardIcon(QStyle.SP_DirIcon))
        self.group_button.setToolButtonStyle(Qt.ToolButtonIconOnly)
        _set_tip(self.group_button, GROUP_TIP)
        self.group_button.clicked.connect(self.group_selected)
        self.duplicate_button = _compact_button(
            "Duplicate", "layer-duplicate", DUPLICATE_TIP
        )
        self.duplicate_button.clicked.connect(self.duplicate_layer)
        self.delete_button = _compact_button("Delete", "layer-remove", DELETE_TIP)
        self.delete_button.clicked.connect(self.delete_layer)

        self.opacity = QSlider(Qt.Horizontal)
        self.opacity.setRange(0, 100)
        self.opacity.setValue(100)
        self.opacity.valueChanged.connect(self._on_opacity_changed)
        self.opacity.sliderPressed.connect(self._on_opacity_pressed)
        self.opacity.sliderReleased.connect(self._on_opacity_released)

        self.blend = QComboBox()
        # **A combo's minimum width is its longest item unless told otherwise**,
        # and that is a dock-width decision rather than a combo detail. Measured
        # here: one item ("Normal") asks 87px, twelve ask 128px, which put this
        # dock at 214px against a 175px guard: the widest label, "Color
        # Dodge", setting the floor for the whole panel.
        #
        # Three characters brings it to 83px, just under the single-item
        # figure, so the full vocabulary costs no width at all. The closed combo
        # elides only if the dock is dragged narrower than the rest of the panel
        # allows; the popup is sized independently and always shows full labels.
        self.blend.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.blend.setMinimumContentsLength(3)
        for group_index, group in enumerate(BLEND_MODE_GROUPS):
            if group_index > 0:
                self.blend.insertSeparator(self.blend.count())
            for mode in group:
                self.blend.addItem(blend_mode_label(mode), mode)
        self.blend.currentIndexChanged.connect(self._on_blend_changed)

        # Word wrap stays on so the note's text can never set the dock's minimum
        # width; the indexed text is one short line, its full reason the tooltip.
        self.note = QLabel()
        self.note.setWordWrap(True)

        self.merge_button = _compact_button("Merge Down", "layer-merge-down", MERGE_TIP)
        self.merge_button.clicked.connect(self.merge_button_clicked)

        # The frame row, shown only in Frame View. Its minimum is the dock's
        # floor while it shows, which is above the dock's default width.
        self.frame_prev_button = _compact_button(
            "Previous Frame", "frame-prev", "Show the frame before this one."
        )
        self.frame_prev_button.clicked.connect(lambda: self.step_frame(-1))
        self.frame_next_button = _compact_button(
            "Next Frame", "frame-next", "Show the frame after this one."
        )
        self.frame_next_button.clicked.connect(lambda: self.step_frame(+1))
        for button in (self.frame_prev_button, self.frame_next_button):
            button.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self.frame_label = _ElidedLabel((WIDEST_FRAME_POSITION, SKIPPED_FRAME_LABEL))
        self.frame_label.setAlignment(Qt.AlignCenter)
        self.frame_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        self.frame_delay = claim_return(QSpinBox())
        self.frame_delay.setRange(MIN_FRAME_DELAY_MS, MAX_FRAME_DELAY_MS)
        self.frame_delay.setSingleStep(FRAME_DELAY_STEP_MS)
        self.frame_delay.setSuffix(" ms")
        # Text typed below the floor snaps up to it, so what shows is what saves.
        self.frame_delay.setCorrectionMode(QAbstractSpinBox.CorrectToNearestValue)
        self.frame_delay.setToolTip(FRAME_DELAY_TIP)
        self.frame_delay.setStatusTip(FRAME_DELAY_TIP)
        self.frame_delay.valueChanged.connect(self._on_delay_changed)
        # Committed once, not per tick: a spin drag would be twenty undo steps.
        self.frame_delay.editingFinished.connect(self.commit_pending_delay)
        self.onion_button = _compact_button(
            "Onion Skin",
            "frame-onion",
            "Show the neighbouring frames faintly under this one.",
        )
        self.onion_button.setCheckable(True)
        self.onion_button.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self.onion_button.toggled.connect(self._on_onion_button_toggled)
        self.play_button = _compact_button(
            "Play Animation",
            "frame-play",
            "Play the frames in a loop on the canvas. Click the canvas or "
            "press Escape to stop.",
        )
        self.play_button.setCheckable(True)
        self.play_button.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self.play_button.toggled.connect(self.play_toggled.emit)

        self.frame_row = QWidget()
        frame_line = QHBoxLayout(self.frame_row)
        frame_line.setContentsMargins(0, 0, 0, 0)
        for widget in (
            self.frame_prev_button,
            self.frame_next_button,
            self.frame_label,
            self.frame_delay,
            self.onion_button,
            self.play_button,
        ):
            frame_line.addWidget(widget)
        self.frame_row.setVisible(False)

        #: Which buttons carry which icon, for the re-issue a theme switch
        #: needs. A list rather than a walk over the panel's children: only
        #: these have an icon, and a walk would have to ask each child which
        #: name it was built from anyway.
        self._icon_buttons = (
            (self.add_button, "layer-add"),
            (self.duplicate_button, "layer-duplicate"),
            (self.delete_button, "layer-remove"),
            (self.raise_button, "layer-raise"),
            (self.lower_button, "layer-lower"),
            (self.merge_button, "layer-merge-down"),
            (self.frame_prev_button, "frame-prev"),
            (self.frame_next_button, "frame-next"),
            (self.onion_button, "frame-onion"),
            (self.play_button, "frame-play"),
        )
        for button, _ in self._icon_buttons:
            button.installEventFilter(self)

        #: Layer operations still waiting on something unbuilt. Driven by the
        #: same list as the Layers menu, so there is exactly one gate rather
        #: than two that can drift. **Empty now that undo exists**, kept
        #: because the seam is what stops the next one being wired twice.
        from daubed.ui.main_window import UNBUILT_LAYER_ACTIONS

        self.unbuilt_buttons = []
        for text in UNBUILT_LAYER_ACTIONS:
            button = _compact_button(text.replace("&", "").replace(" Layer", ""))
            button.setEnabled(False)
            self.unbuilt_buttons.append(button)

        # One row: create and destroy, reorder, merge. Unbuilt buttons get a row
        # each after it; the icon row is one of the dock's floors.
        ops_rows = [
            (
                self.add_button,
                self.group_button,
                self.duplicate_button,
                self.delete_button,
                self.raise_button,
                self.lower_button,
                self.merge_button,
            ),
        ]
        ops_rows.extend((button,) for button in self.unbuilt_buttons)

        ops_box = QVBoxLayout()
        for row in ops_rows:
            line = QHBoxLayout()
            # Seven glyphs in the existing band without raising the dock floor.
            line.setSpacing(1)
            for button in row:
                line.addWidget(button)
            ops_box.addLayout(line)

        # Blend's label lives in its tooltip; the combo's face names the mode.
        blending = QHBoxLayout()
        blending.addWidget(QLabel("Opacity"))
        blending.addWidget(self.opacity, 1)
        blending.addWidget(self.blend)

        body = QVBoxLayout()
        body.addWidget(self.list)
        body.addWidget(self.frame_row)
        body.addLayout(ops_box)
        body.addLayout(blending)
        body.addWidget(self.note)

        contents = QWidget()
        contents.setLayout(body)
        self.setWidget(contents)

        self.set_document(None)

    # ------------------------------------------------------------------
    # Document
    # ------------------------------------------------------------------

    def reload_icons(self) -> None:
        """Re-issue every icon button, the stack's and the frame row's,
        after the palette changed.

        The thumbnails too: each is painted over the list's base colour, which
        a theme switch moves.
        """
        for button, icon_name in self._icon_buttons:
            _set_button_icon(button, icon_name)
        self.group_button.setIcon(self.style().standardIcon(QStyle.SP_DirIcon))
        self.sync_thumbnails(force=True)

    def eventFilter(self, watched, event):
        if event.type() == QEvent.PaletteChange:
            for button, name in self._icon_buttons:
                if button is watched:
                    _set_button_icon(button, name)
                    break
        return super().eventFilter(watched, event)

    # ------------------------------------------------------------------
    # Thumbnails
    # ------------------------------------------------------------------

    @property
    def thumbnail_box(self) -> int:
        """The thumbnail side in pixels, or `THUMBNAILS_OFF`."""
        return self._thumbnail_box

    def set_thumbnail_box(self, box: int) -> None:
        """Change the size (0 for Off) and re-render every thumbnail once.

        The box is part of the cache key, so no entry survives a change; Off
        drops the cache outright rather than keeping images nothing shows.
        """
        box = normalise_thumbnail_box(box)
        if box == self._thumbnail_box:
            return
        self._thumbnail_box = box
        self._apply_icon_size()
        if box == THUMBNAILS_OFF:
            self._thumbnails.clear()
        self.sync_thumbnails(force=True)

    def _apply_icon_size(self) -> None:
        box = self._thumbnail_box
        self.list.setIconSize(
            self._default_icon_size if box == THUMBNAILS_OFF else QSize(box, box)
        )

    def sync_thumbnails(self, force: bool = False) -> None:
        """Bring every row's icon up to date in place, without rebuilding.

        For the paths that change pixels but not the layer list: a stroke, a
        palette edit. Rows are matched by layer uid rather than position,
        because the window can call this after a reorder and before the
        rebuild that follows it; a row whose layer is gone is left for that
        rebuild.

        Held to `THUMBNAIL_TICK_BUDGET_MS`: what is left over renders on later
        event-loop turns, so a pending row may still show its old picture or a
        placeholder when this returns.
        """
        self._sync_thumbnails(force, None)

    def _sync_thumbnails(self, force: bool, budget_ms: float | None) -> None:
        # Saved and restored, never cleared: a tick can fire inside a nested
        # `processEvents` while the flag is held, and must leave it held.
        rebuilding = self._rebuilding
        self._rebuilding = True
        try:
            self._apply_thumbnails(force, budget_ms)
        finally:
            self._rebuilding = rebuilding

    @property
    def has_pending_thumbnails(self) -> bool:
        """Whether some row is still waiting for its thumbnail."""
        return self._thumb_timer.isActive()

    def render_pending(self) -> None:
        """Render every pending thumbnail now rather than on the timer."""
        if self._thumb_timer.isActive():
            self._thumb_timer.stop()
            self._sync_thumbnails(False, math.inf)

    def _render_deferred_thumbnails(self) -> None:
        """The timer's callback: one budgeted pass over the panel as it is
        *now*, so a document switched to since it was started is the one
        rendered, and the one switched away from never is."""
        if self._document is None or self._thumbnail_box == THUMBNAILS_OFF:
            return
        # A tick opens a fresh turn's budget; fired, the timer is already idle.
        self._thumb_timer.stop()
        self.sync_thumbnails()

    def event(self, event) -> bool:
        # The ratio is in the cache key, so a screen at the same ratio re-renders nothing.
        if event.type() == _SCREEN_CHANGE_EVENT:
            self._resync_for_screen()
        return super().event(event)

    def _resync_for_screen(self, *_args) -> None:
        if self._document is not None:
            self.sync_thumbnails()

    def _apply_thumbnails(self, force: bool, budget_ms: float | None = None) -> None:
        """Set each row's icon from the cache. Callers hold `_rebuilding`.

        **`setIcon` emits `itemChanged`**, the same signal a tick or a rename
        does, and `_on_item_changed` would read the row back into the model.
        Between a menu edit and the rebuild after it the row is stale, so an
        unguarded icon write would record an edit that reverts the user's.

        Renders for `budget_ms` (`THUMBNAIL_TICK_BUDGET_MS` when None), the
        rows on screen first, and leaves the rest to the timer. A pending row
        keeps the picture its layer last had, which on an undo is the whole
        point: every undo rebuilds the rows, and a placeholder flashing on
        each one would be worse than a few frames of old colours. Only a row
        whose layer has no picture at all gets the placeholder.
        """
        document = self._document
        if document is None:
            self._thumbnails.clear()
            self._thumb_timer.stop()
            return
        box = self._thumbnail_box
        for row, node in enumerate(self._rows):
            if node.kind != "group":
                continue
            item = self.list.item(row)
            key = ("folder", box)
            if force or item.data(_IMAGE_KEY_ROLE) != key:
                style = self.list.style()
                side = box or style.pixelMetric(QStyle.PM_SmallIconSize)
                pixmap = QPixmap(side, side)
                pixmap.fill(Qt.transparent)
                painter = QPainter(pixmap)
                style.standardIcon(QStyle.SP_DirIcon).paint(painter, pixmap.rect())
                painter.end()
                item.setIcon(QIcon(pixmap))
                item.setData(_IMAGE_KEY_ROLE, key)
        if box == THUMBNAILS_OFF:
            self._thumb_timer.stop()
            for row in range(self.list.count()):
                item = self.list.item(row)
                if not item.data(_GROUP_ROLE) and item.data(_IMAGE_KEY_ROLE) is not None:
                    item.setIcon(QIcon())
                    item.setData(_IMAGE_KEY_ROLE, None)
            return
        if budget_ms is None:
            budget_ms = THUMBNAIL_TICK_BUDGET_MS
        # A batch already pending means this turn (or an earlier one) has spent
        # its budget: the window can run two passes in one turn (a rebuild,
        # then the title's sync), so a second one renders nothing new.
        held = self._thumb_timer.isActive()
        ratio = self.list.devicePixelRatioF()
        images, pending = self._thumbnails.sync_within(
            self._layers_by_priority(),
            document.palette,
            box,
            ratio,
            budget_s=0.0 if held else budget_ms / 1000,
            min_renders=0 if held else 1,
        )
        palette = self.list.palette()
        base = palette.color(QPalette.Base)
        layers = {layer.uid: layer for layer in document.layers}
        for row in range(self.list.count()):
            item = self.list.item(row)
            uid = item.data(_UID_ROLE)
            image = images.get(uid)
            if image is None and uid in pending:
                image = pending[uid]
                if image is None:
                    self._set_placeholder(item, layers[uid], box, ratio, palette, force)
                    continue
            if image is None:
                continue
            key = image.cacheKey()
            if not force and item.data(_IMAGE_KEY_ROLE) == key:
                continue
            item.setIcon(_thumbnail_icon(image, base))
            item.setData(_IMAGE_KEY_ROLE, key)
        if pending:
            self._thumb_timer.start()
        else:
            self._thumb_timer.stop()

    def _layers_by_priority(self) -> list:
        """Every layer, the ones whose rows are on screen first, then the
        rest top-down. A layer with no row yet (the window can sync before
        the rebuild after an add) goes last, in the same top-down order."""
        layers = {layer.uid: layer for layer in self._document.layers}
        listing = self.list
        on_screen, off_screen = [], []
        viewport = listing.viewport().rect() if listing.isVisible() else None
        for row in range(listing.count()):
            item = listing.item(row)
            layer = layers.pop(item.data(_UID_ROLE), None)
            if layer is None:
                continue
            if viewport is not None and viewport.intersects(listing.visualItemRect(item)):
                on_screen.append(layer)
            else:
                off_screen.append(layer)
        return on_screen + off_screen + (
            [] if self._document.layer_groups else list(reversed(list(layers.values())))
        )

    def _set_placeholder(self, item, layer, box, ratio, palette, force) -> None:
        height, width = layer.pixels.shape[:2]
        size = thumbnail_size(width, height, device_box(box, ratio))
        base = palette.color(QPalette.Base)
        mid = palette.color(QPalette.Mid)
        key = (_PLACEHOLDER, size, float(ratio), base.rgba(), mid.rgba())
        if not force and item.data(_IMAGE_KEY_ROLE) == key:
            return
        item.setIcon(_placeholder_icon(size, ratio, base, mid))
        item.setData(_IMAGE_KEY_ROLE, key)

    @property
    def document(self):
        return self._document

    def set_document(self, document) -> None:
        """Show `document`, or nothing if None.

        `None` is a first-class path, not a corner: closing and reopening a
        document is exactly where a panel leaks the previous one's rows.

        The layer selection is cleared for a different document and pruned for
        the same one, which is how every undo, redo and menu edit arrives. A
        prune that leaves a lone selection clears the stored extras as well,
        so an undo that later restores an old active layer cannot bring back
        a multi-selection the user had already left.
        """
        # A delay typed but not yet committed belongs to the document leaving.
        self.commit_pending_delay()
        if document is not self._document:
            self._opacity_gesture = None
            self._selection.clear()
            # Opening/switching shows the stored collapse state. It is not
            # a request to select the saved active leaf again.
            self._shown_active = (
                self._selection.active_node(document) if document is not None else None
            )
        elif document is not None:
            self._selection.prune(document)
            if not self._selection.is_multi(document):
                self._selection.clear()
        self._document = document
        self._rebuild()

    def _rebuild(self) -> bool:
        self._rebuilding = True
        try:
            self.list.clear()
            self._rows = []
            self._row_by_uid.clear()
            document = self._document
            if document is None:
                self._thumbnails.clear()
                self._thumb_timer.stop()
                self.note.setText("No image open.")
                self.note.setToolTip("")
                self.note.setVisible(True)
                self._set_controls_enabled(False)
            else:
                self._fill_rows(document)
        finally:
            self._rebuilding = False
        moved = self._show_selection()
        if self._document is not None:
            self._sync_controls()
        if moved:
            self.layer_selection_changed.emit()
        return moved

    def _fill_rows(self, document) -> None:
        """Build the visible rows and restore current by node identity."""
        active = self._selection.active_node(document)
        if active != self._shown_active:
            self._reveal_node(active)
        self._shown_active = active
        self._rows = display_rows(document)
        lookup = {node.uid: node for node in (*document.layers, *document.layer_groups)}
        for row, node in enumerate(self._rows):
            target = lookup[node.uid]
            self._row_by_uid[node.uid] = row
            item = QListWidgetItem(target.name)
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable | Qt.ItemIsEditable)
            item.setCheckState(Qt.Checked if target.visible else Qt.Unchecked)
            item.setData(_UID_ROLE, node.uid)
            item.setData(_LOCKED_ROLE, target.locked)
            if document.layer_groups:
                item.setData(_DEPTH_ROLE, node.depth)
            if node.kind == "group":
                item.setData(_GROUP_ROLE, True)
                item.setData(_COLLAPSED_ROLE, node.uid in document.collapsed_groups)
            self.list.addItem(item)
        self._apply_thumbnails(force=True)
        self.list.setCurrentRow(self._row_by_uid.get(active[1], -1))

    def active_node_value(self):
        document = self._document
        return active_group(document) or document.active_layer

    def _node_value(self, node):
        kind, uid = node
        document = self._document
        if kind == "layer":
            return document.layers[document.layer_index_by_uid(uid)]
        return next(group for group in document.layer_groups if group.uid == uid)

    def _reveal_node(self, node) -> bool:
        document = self._document
        target = self._node_value(node)
        parent = target.parent if node[0] == "group" else target.group_uid
        collapsed = document.collapsed_groups
        document.collapsed_groups -= {
            group.uid for group in ancestors(document.layer_groups, parent)
        }
        return document.collapsed_groups != collapsed

    def reveal_active(self) -> None:
        """Reveal the history-selected node, even if it kept the same uid."""
        if self._document is not None:
            self._reveal_node(self._selection.active_node(self._document))

    def _toggle_collapsed(self, uid: int) -> None:
        document = self._document
        scroll = self.list.verticalScrollBar().value()
        document.collapsed_groups ^= {uid}
        # Drop newly obscured extras, not the active node. Disclosure is view
        # state and must neither activate its folder nor preempt a live tool.
        self._selection.select_uids(self._selection.member_uids(document))
        moved = self._rebuild()
        self.list.verticalScrollBar().setValue(scroll)
        if not moved:
            self.layer_selection_changed.emit()

    def _sync_rows_in_place(self) -> None:
        """Bring every row's checkbox and padlock up to its layer, without a
        rebuild, which would clear the list and can move its scroll position
        under the pointer."""
        document = self._document
        layers = {node.uid: node for node in (*document.layers, *document.layer_groups)}
        rebuilding = self._rebuilding
        # `setCheckState` and `setData` emit `itemChanged`, which must not
        # read back as a tick or a rename.
        self._rebuilding = True
        try:
            for row in range(self.list.count()):
                item = self.list.item(row)
                layer = layers.get(item.data(_UID_ROLE))
                if layer is None:
                    continue
                state = Qt.Checked if layer.visible else Qt.Unchecked
                if item.checkState() != state:
                    item.setCheckState(state)
                if item.data(_LOCKED_ROLE) != layer.locked:
                    item.setData(_LOCKED_ROLE, layer.locked)
        finally:
            self._rebuilding = rebuilding

    def _row_for(self, model_index: int) -> int:
        return self._row_by_uid.get(self._document.layers[model_index].uid, -1)

    def _model_index_for(self, row: int) -> int | None:
        node = self._rows[row]
        return self._document.layer_index_by_uid(node.uid) if node.kind == "layer" else None

    def has_layer_row(self, index: int) -> bool:
        """Whether the layer has a row, even if it is scrolled out of sight."""
        return self._document is not None and self._row_for(index) >= 0

    def select_layer(self, index: int) -> None:
        """Select a model layer through the row's delay commit and change signal."""
        document = self._document
        if document is None:
            return
        node = ("layer", document.layers[index].uid)
        if self._reveal_node(node):
            # Activate before rebuilding so it doesn't reveal the row being left.
            changed = self._activate_node(node)
            selection_changed = self._rebuild()
            if changed:
                self.active_layer_changed.emit()
            elif not selection_changed:
                # Move enablement also depends on which groups are expanded.
                self.layer_selection_changed.emit()
        else:
            self.list.setCurrentRow(self._row_for(index))

    # ------------------------------------------------------------------
    # Layer selection
    # ------------------------------------------------------------------

    def selected_indices(self) -> list[int]:
        """Explicitly selected pixel layers' indices, bottom-first."""
        if self._document is None:
            return []
        return self._selection.member_indices(self._document)

    def selected_nodes(self) -> list[commands.Node]:
        return self._selection.member_nodes(self._document) if self._document is not None else []

    def selection_has_group(self) -> bool:
        return any(kind == "group" for kind, _ in self.selected_nodes())

    def is_multi_selected(self) -> bool:
        return len(self.selected_nodes()) > 1

    def can_delete_selected(self) -> bool:
        """Whether Delete has something to do: at least one layer would stay."""
        document = self._document
        if document is None:
            return False
        if not document.layer_groups:
            return len(self.selected_indices()) < len(document.layers)
        nodes = set(self.selected_nodes())
        return any(
            ("layer", layer.uid) not in nodes
            and not any(
                ("group", group.uid) in nodes
                for group in ancestors(document.layer_groups, layer.group_uid)
            )
            for layer in document.layers
        )

    def can_move_selected(self, to) -> bool:
        """Whether moving the selection by `to` (one of
        `commands.MOVE_DIRECTIONS`) would move anything."""
        document = self._document
        if document is None:
            return False
        if document.layer_groups:
            return commands.can_move_nodes(document, self.selected_nodes(), to)
        count = len(document.layers)
        order = commands.moved_layer_order(count, self.selected_indices(), to)
        return order != list(range(count))

    def move_refused_by_depth(self, to) -> bool:
        """Whether moving the selection by `to` would move something but is
        refused only because a group would nest too deep."""
        document = self._document
        if document is None or not document.layer_groups:
            return False
        nodes = self.selected_nodes()
        return commands.nodes_would_move(document, nodes, to) and not commands.can_move_nodes(
            document, nodes, to
        )

    def _on_select_requested(self, uid: int, mode: str) -> None:
        document = self._document
        if document is None:
            return
        if mode == SELECT_TOGGLE:
            self._selection.toggle(document, uid)
        else:
            self._selection.select_range(document, uid, add=mode == SELECT_RANGE_ADD)
        self._selection_edited()

    def _on_plain_press(self, uid: int) -> None:
        """After the press made its row current: the row alone is selected,
        the already-active row included, where no row change fires."""
        if self._document is None:
            return
        self._selection.select_only(uid)
        self._selection_edited()

    def _selection_edited(self) -> None:
        moved = self._show_selection()
        if moved:
            self._opacity_gesture = None
        self._sync_controls()
        if moved:
            self.layer_selection_changed.emit()

    def _show_selection(self) -> bool:
        """Show the selection in the rows and the frame. Returns whether it
        differs from what was last announced, for the caller to announce once
        the buttons follow too."""
        document = self._document
        uids = tuple(uid for _, uid in self.selected_nodes())
        self._framed_uid = (
            self._selection.active_node(document)[1] if len(uids) > 1 else None
        )
        selection = QItemSelection()
        model = self.list.model()
        for uid in uids:
            if uid in self._row_by_uid:
                cell = model.index(self._row_by_uid[uid], 0)
                selection.select(cell, cell)
        rebuilding = self._rebuilding
        self._rebuilding = True
        try:
            self.list.selectionModel().select(
                selection, QItemSelectionModel.ClearAndSelect
            )
        finally:
            self._rebuilding = rebuilding
        self.list.viewport().update()
        # The document by identity: a tuple compare would call its `__eq__`.
        last = self._published
        self._published = (document, uids)
        # A new document is announced by whoever handed it out, once every
        # other panel has it too; announcing it here would gate the menu early.
        return last is not None and last[0] is document and last[1] != uids

    # ------------------------------------------------------------------
    # Control state
    # ------------------------------------------------------------------

    def _set_controls_enabled(self, enabled: bool) -> None:
        for widget in (
            self.raise_button,
            self.lower_button,
            self.add_button,
            self.group_button,
            self.duplicate_button,
            self.delete_button,
            self.merge_button,
            self.opacity,
            self.blend,
            self.frame_prev_button,
            self.frame_next_button,
            self.frame_delay,
            self.onion_button,
            self.play_button,
        ):
            widget.setEnabled(enabled)
        if not enabled:
            self.frame_label.setText("")
            self._delay_uid = None
            self._delay_dirty = False

    def _sync_controls(self) -> None:
        """Reflect the active layer, and gate what this document type allows."""
        document = self._document
        if document is None:
            return

        indexed = document.kind is PixelKind.INDEX8
        index = document.active_index
        group = active_group(document)
        layer = self.active_node_value()
        count = len(self.selected_nodes())
        multi = count > 1
        has_group = self.selection_has_group()

        # Greyed when no member could move: a block pressed against the top
        # cannot rise, wherever its other members are.
        self.raise_button.setEnabled(self.can_move_selected(1))
        self.lower_button.setEnabled(self.can_move_selected(-1))
        self.duplicate_button.setEnabled(True)
        # A document with no layers has no valid state to be in, so the last
        # one is not deletable. Greyed rather than live-then-refused.
        self.delete_button.setEnabled(self.can_delete_selected())
        # The bottom layer has nothing beneath it. The *other* refusal (a
        # non-Normal blend with layers under the pair) is deliberately not
        # gated here: it depends on three layers' modes at once, so a greyed
        # button could not say which one to change, and the message can.
        # Several selected, it merges the selection, refusals shown not gated.
        self.merge_button.setEnabled(not has_group and (index > 0 or multi))
        if multi:
            delete_tip = (
                DELETE_MANY_TIP.format(count=count)
                if self.can_delete_selected()
                else DELETE_ALL_TIP
            )
            tips = (
                (self.raise_button, RAISE_MANY_TIP.format(count=count)),
                (self.lower_button, LOWER_MANY_TIP.format(count=count)),
                (self.duplicate_button, DUPLICATE_MANY_TIP.format(count=count)),
                (self.delete_button, delete_tip),
                (self.merge_button, MERGE_MANY_TIP.format(count=count)),
            )
        else:
            tips = (
                (self.raise_button, RAISE_TIP),
                (self.lower_button, LOWER_TIP),
                (self.duplicate_button, DUPLICATE_TIP),
                (self.delete_button, DELETE_TIP),
                (self.merge_button, MERGE_TIP),
            )
        for button, tip in tips:
            if has_group:
                if button is self.merge_button:
                    tip = MERGE_GROUP_TIP
                elif button is self.delete_button and not self.can_delete_selected():
                    tip = DELETE_ALL_TIP
                elif multi:
                    tip = tip.replace("selected layers", "selected layers and layer groups")
                else:
                    tip = tip.replace("selected layer", "selected layer group")
            _set_tip(button, tip)

        # Imported here, like the unbuilt-action list above: main_window
        # imports this module, so a module-scope import back would close
        # the loop.
        from daubed.ui.main_window import NO_TRANSPARENT_INDEX

        can_add = document.can_add_blank_layer()
        self.add_button.setEnabled(can_add)
        add_reason = (
            ("Add a new empty layer as the top member of the selected layer group."
             if group is not None else "Add a new empty layer above the selected one.")
            if can_add
            else NO_TRANSPARENT_INDEX
        )
        self.add_button.setStatusTip(add_reason)
        self.add_button.setToolTip(f"Add. {add_reason}")
        can_group = self.can_group_selected()
        self.group_button.setEnabled(can_group)
        _set_tip(self.group_button, GROUP_TIP if can_group else GROUP_DEPTH_TIP)

        # Disabled rather than hidden: hiding them would make an indexed
        # document look like a different program, and the reason is worth
        # stating where someone hovers.
        self.opacity.setEnabled(not indexed)
        self.blend.setEnabled(not indexed)
        noun = "Layer group" if group is not None else "Layer"
        self.opacity.setToolTip(INDEXED_BLEND_REASON if indexed else f"{noun} opacity")
        self.blend.setToolTip(INDEXED_BLEND_REASON if indexed else f"{noun} blend mode")
        self.note.setText(INDEXED_NOTE if indexed else "")
        self.note.setToolTip(INDEXED_BLEND_REASON if indexed else "")
        self.note.setVisible(indexed)

        blocked = self.opacity.blockSignals(True)
        self.opacity.setValue(int(round(layer.opacity * 100)))
        self.opacity.blockSignals(blocked)

        blocked = self.blend.blockSignals(True)
        has_pass = self.blend.itemText(0) == "Pass Through"
        if group is not None and not has_pass:
            self.blend.insertItem(0, "Pass Through")
        elif group is None and has_pass:
            self.blend.removeItem(0)
        position = self.blend.findData(layer.blend_mode) if layer.blend_mode is not None else 0
        self.blend.setCurrentIndex(position if position >= 0 else 0)
        self.blend.blockSignals(blocked)

        self._sync_frame_row()

    def _sync_frame_row(self) -> None:
        """Show the active layer's place in the frame sequence and its delay."""
        document = self._document
        index = document.active_index
        layer = document.layers[index]
        count = len(frame_sequence(document))
        position = frame_position(document, index)
        if position is None:
            self.frame_label.setText(SKIPPED_FRAME_LABEL)
            self.frame_label.setToolTip(SKIPPED_FRAME_TIP)
        else:
            self.frame_label.setText(f"{position + 1} / {count}")
            self.frame_label.setToolTip(f"Frame {position + 1} of {count}")
        stepping = count >= 2
        self.frame_prev_button.setEnabled(stepping)
        self.frame_next_button.setEnabled(stepping)
        self.play_button.setEnabled(stepping)
        group = active_group(document)
        self.frame_delay.setEnabled(group is None)
        tip = "Select a layer to set its frame delay." if group is not None else FRAME_DELAY_TIP
        self.frame_delay.setToolTip(tip)
        self.frame_delay.setStatusTip(tip)
        self.onion_button.setEnabled(True)

        # A layer with no delay of its own exports at the codec default (a
        # lone GIF frame at 0).
        delay = DEFAULT_DELAY_MS if layer.frame is None else layer.frame.delay_ms
        # Under the rebuild guard: a sync must never read as an edit.
        rebuilding = self._rebuilding
        self._rebuilding = True
        try:
            self.frame_delay.setValue(delay)
        finally:
            self._rebuilding = rebuilding
        self._delay_uid = layer.uid if group is None else None
        self._delay_dirty = False

    # ------------------------------------------------------------------
    # Frames
    # ------------------------------------------------------------------

    @property
    def frame_view_enabled(self) -> bool:
        return self._frame_view

    def set_frame_view(self, enabled: bool) -> None:
        """Show the frame row while Frame View is on, and only then.

        The row's minimum is the widest in the panel, so while it shows it is
        the dock's floor (307px at font height 18, against a 243px request).
        A hidden row drops out of the layout and the floor falls back.
        """
        self._frame_view = bool(enabled)
        self.frame_row.setVisible(self._frame_view)
        # The row takes its height from the list, which would otherwise shrink
        # under a selected row at its bottom edge.
        item = self.list.currentItem()
        if item is not None:
            self.list.scrollToItem(item)

    @property
    def can_step_frames(self) -> bool:
        """Whether Previous/Next Frame have somewhere to go: Frame View is on
        and there are at least two frames."""
        document = self._document
        return (
            self._frame_view
            and document is not None
            and len(frame_sequence(document)) >= 2
        )

    def frame_step_target(self, delta: int) -> int | None:
        """The layer `delta` frames from the active one (see
        `core.frames.frame_step`), or None when there is nowhere to step."""
        document = self._document
        if document is None:
            return None
        return frame_step(document, document.active_index, delta)

    def step_frame(self, delta: int) -> bool:
        """Select the layer `delta` frames away, through the list, so the
        selection, the controls and `active_layer_changed` all follow."""
        if not self.can_step_frames:
            return False
        target = self.frame_step_target(delta)
        if target is None:
            return False
        self.select_layer(target)
        return True

    def set_onion_checked(self, checked: bool) -> None:
        """Reflect the window's onion state without emitting `onion_toggled`."""
        blocked = self.onion_button.blockSignals(True)
        self.onion_button.setChecked(bool(checked))
        self.onion_button.blockSignals(blocked)

    def _on_onion_button_toggled(self, checked: bool) -> None:
        self.onion_toggled.emit(checked)

    def set_play_checked(self, checked: bool) -> None:
        """Reflect the window's playback state without emitting `play_toggled`."""
        blocked = self.play_button.blockSignals(True)
        self.play_button.setChecked(bool(checked))
        self.play_button.blockSignals(blocked)

    def _on_delay_changed(self, _value: int) -> None:
        if self._rebuilding or self._document is None:
            return
        self._delay_dirty = True

    def commit_pending_delay(self) -> None:
        """Record the spin's value on the layer it was showing, once, and only
        if the user changed it.

        Public because the window calls it before every save and close: a
        shortcut or the close box never moves focus out of the spin, so
        `editingFinished` has not fired for a delay still being typed.
        """
        # Text still being typed is not the value yet; settle it first.
        self.frame_delay.interpretText()
        document = self._document
        if document is None or not self._delay_dirty or self._delay_uid is None:
            return
        self._delay_dirty = False
        index = document.layer_index_by_uid(self._delay_uid)
        if index is None:
            return
        if commands.set_layer_field(
            document,
            index,
            "frame",
            FrameInfo(self.frame_delay.value()),
            description="Frame Delay",
        ):
            self.document_changed.emit()

    # ------------------------------------------------------------------
    # Edits
    # ------------------------------------------------------------------

    def _changed(self) -> None:
        self._sync_controls()
        self.document_changed.emit()

    def _field_targets(self, node) -> list[commands.Node]:
        members = self.selected_nodes()
        return members if node in members else [node]

    def _set_node_field(self, nodes, name, value, *, description=None, merge_into=None) -> bool:
        document = self._document
        if document.layer_groups:
            return commands.set_nodes_field(
                document, nodes, name, value, description=description, merge_into=merge_into,
            )
        return commands.set_layers_field(
            document, [document.layer_index_by_uid(uid) for _, uid in nodes], name, value,
            description=description, merge_into=merge_into,
        )

    def _on_item_changed(self, item: QListWidgetItem) -> None:
        """One handler for both the checkbox and the rename.

        Qt reports them through the same signal, and telling them apart by
        comparing against the model is more reliable than tracking which edit
        was in progress. **That comparison is also what keeps a rename to its
        own row**: visibility spreads to the selection only when the row's
        check differs from its layer, so renaming one row of a selection with
        mixed visibility does not push that row's visibility onto the rest.
        """
        if self._rebuilding or self._document is None:
            return
        row = self._rows[self.list.row(item)]
        node = row.kind, row.uid
        target = self._node_value(node)
        visible = item.checkState() == Qt.Checked
        changed = False
        if visible != target.visible:
            changed = self._set_node_field(
                self._field_targets(node), "visible", visible, description="Layer Visibility"
            )
            # A selected ancestor may absorb the toggle without an edit.
            if changed or self._document.layer_groups:
                self._sync_rows_in_place()

        name = item.text().strip()
        if name:
            changed |= self._set_node_field(
                [node], "name", name, description="Rename Layer"
            )
        else:
            # An empty name is not a rename, it is a lost row. Put the old one
            # back rather than storing a layer nobody can identify.
            blocked = self.list.blockSignals(True)
            item.setText(target.name)
            self.list.blockSignals(blocked)

        if changed:
            self._changed()

    def _toggle_lock(self, uid: int) -> None:
        """Lock or unlock the layer whose padlock was clicked, by uid, which
        need not be the active one; the current row stays where it was. On a
        member of a multi-selection the new state goes to every member.

        The rows are updated in place rather than rebuilt: a rebuild clears the
        list, which can move its scroll position under the pointer.
        """
        document = self._document
        if document is None:
            return
        row = self._row_by_uid.get(uid)
        if row is None:
            return
        node = self._rows[row].kind, uid
        locked = not self._node_value(node).locked
        targets = self._field_targets(node)
        if self._set_node_field(
            targets, "locked", locked, description=self.lock_description(locked, targets)
        ):
            self._sync_rows_in_place()
            self._changed()

    def _on_row_selected(self, row: int) -> None:
        """The current row changed, by a click or by `select_layer`.

        A plain click collapses the selection itself (`_on_plain_press`), so
        this is for every other activation: Select Layer Above, a frame step,
        the arrow keys. Onto a member the selection is kept, onto any other
        row it collapses to that row, the strip's Ctrl+Tab rule.
        """
        if self._rebuilding or self._document is None or row < 0:
            return
        target = self._rows[row]
        if not self._activate_node((target.kind, target.uid)):
            return
        moved = self._show_selection()
        self._sync_controls()
        self.active_layer_changed.emit()
        if moved:
            self.layer_selection_changed.emit()

    def _activate_node(self, node: commands.Node) -> bool:
        document = self._document
        if node == self._shown_active and node == self._selection.active_node(document):
            return False
        # A delay typed but not yet committed belongs to the layer being left.
        self.commit_pending_delay()
        members = self._selection.member_uids(document)
        kind, uid = node
        if kind == "group":
            # Settle a live tool before the representative leaf changes or the
            # new group makes it unwritable. This applies even to a stale
            # active_group or a Ctrl-selected group with the same anchor index.
            self.commit_requested.emit()
            document.active_index = span(document.layers, document.layer_groups, uid)[1] - 1
            document.active_group = uid
        else:
            document.active_index = document.layer_index_by_uid(uid)
            document.active_group = None
        if uid not in members:
            self._selection.select_only(uid)
        self._opacity_gesture = None
        self._shown_active = node
        return True

    def rename_active(self, name: str) -> bool:
        return self._set_node_field([self._selection.active_node(self._document)], "name", name,
                                    description="Rename Layer")

    def set_selected_field(
        self, name: str, value, *, description: str | None = None, merge_into=None
    ) -> bool:
        """Set one layer field on every selected layer as one undo step
        (`commands.set_layers_field`, `merge_into` included). Returns whether
        anything changed.

        The selection is unchanged. Every row's checkbox and padlock follow
        in place; nothing is emitted, so a caller outside the panel follows
        it as after any layer edit.
        """
        document = self._document
        if document is None:
            return False
        changed = self._set_node_field(
            self.selected_nodes(),
            name,
            value,
            description=description,
            merge_into=merge_into,
        )
        if changed:
            self._sync_rows_in_place()
        return changed

    def lock_description(self, locked: bool, nodes=None) -> str:
        """The undo label for locking or unlocking the selection: plural only
        when more than one layer will actually change."""
        document = self._document
        changing = 0
        if document is not None:
            changing = sum(
                self._node_value(node).locked != locked
                for node in (self.selected_nodes() if nodes is None else nodes)
            )
        word = "Lock" if locked else "Unlock"
        return f"{word} Layers" if changing > 1 else f"{word} Layer"

    def _on_opacity_pressed(self) -> None:
        self._opacity_gesture = None

    def _on_opacity_changed(self, percent: int) -> None:
        """Record one tick on every selected layer. While the handle is held,
        ticks merge into the drag's one undo item; a wheel or arrow-key step
        is its own gesture.

        The gesture is whatever the tick recorded: a bare item while only one
        layer has changed, a group once several have, which later ticks merge
        into by layer."""
        if self._rebuilding or self._document is None or not self.opacity.isEnabled():
            return
        dragging = self.opacity.isSliderDown()
        history = self._document.history
        before = len(history.undo_items()) if dragging else 0
        if self.set_selected_field(
            "opacity",
            percent / 100.0,
            description="Layer Opacity",
            merge_into=self._opacity_gesture if dragging else None,
        ):
            # A group may drop a no-op gesture mid-drag. Its predecessor is
            # not part of this gesture, even if it edited the same group.
            undo = history.undo_items() if dragging else ()
            self._opacity_gesture = undo[-1] if undo and len(undo) >= before else None
            self.document_changed.emit()

    def _on_opacity_released(self) -> None:
        """Close the drag. One that ended where it began, on every layer it
        moved, leaves no undo step: the document already holds the old
        values, so the item is dropped. A layer it returned to its start is
        dropped from the step, since an unchanged child costs undo its
        per-layer redraw."""
        item, self._opacity_gesture = self._opacity_gesture, None
        document = self._document
        if item is None or document is None:
            return
        history = document.history
        top = history.undo_items()[-1:]
        if not top or top[0] is not item:
            return
        children = item.items if isinstance(item, GroupItem) else (item,)
        moved = tuple(child for child in children if child.old != child.new)
        if not moved:
            if history.drop_top():
                # Nothing on screen moved, but the Edit menu and History panel did.
                self.document_changed.emit()
        elif len(moved) < len(children):
            history.replace_top(
                moved[0]
                if len(moved) == 1
                else GroupItem(moved, description=item.description)
            )

    def _on_blend_changed(self, position: int) -> None:
        if self._rebuilding or self._document is None or position < 0 or not self.blend.isEnabled():
            return
        mode = self.blend.itemData(position)
        if mode is None and self.blend.itemText(position) != "Pass Through":
            # A separator row between the grouped clusters, not a real mode.
            # `QComboBox.setCurrentIndex` will happily land here.
            return
        if self.set_selected_field("blend_mode", mode, description="Blend Mode"):
            self.document_changed.emit()

    # The stack buttons. Each public `*_selected` method runs one bulk command
    # over the selection, sets the selection it leaves and rebuilds the rows,
    # and returns whether it recorded anything. It emits nothing, so the
    # window's menu can call it between its own commit and refresh; the
    # buttons below wrap it with the panel's signals instead.

    def raise_layer(self) -> None:
        self._move_and_notify(1)

    def lower_layer(self) -> None:
        self._move_and_notify(-1)

    def _move_and_notify(self, to) -> None:
        # A move keeps every layer a live tool latched, so it lands nothing.
        if self.move_selected(to):
            self.document_changed.emit()

    def move_selected(self, to) -> bool:
        """Raise or lower the selected layers one place, or move them to the
        top or bottom (`to` is one of `commands.MOVE_DIRECTIONS`), keeping
        the same layers selected and the same one active."""
        document = self._document
        if document is None or not self.can_move_selected(to):
            return False
        if document.layer_groups:
            moved = commands.move_nodes(document, self.selected_nodes(), to)
        else:
            moved = commands.move_layers(document, self.selected_indices(), to)
        self._rebuild()
        return moved

    def add_layer(self) -> None:
        """A new empty layer above the active one, which alone is selected
        afterwards.

        Guarded here as well as by the button's enabled state: a keyboard
        shortcut or a menu item reaches the same document, and a control being
        greyed is a statement about the UI rather than about the model.
        """
        document = self._document
        if document is None or not document.can_add_blank_layer():
            return
        commands.add_layer(document, document.blank_layer())
        self._selection.clear()
        self._rebuild()
        self.document_changed.emit()

    def duplicate_layer(self) -> None:
        if self._document is None:
            return
        # The copies snapshot the layers, so a live tool must land before it.
        self.commit_requested.emit()
        if self.duplicate_selected():
            self.document_changed.emit()

    def duplicate_selected(self) -> bool:
        """Copy every selected layer directly above itself. The copies are the
        selection afterwards, the active layer's copy active."""
        document = self._document
        if document is None:
            return False
        if document.layer_groups:
            copies = [uid for _, uid in commands.duplicate_nodes(document, self.selected_nodes())]
        else:
            copies = commands.duplicate_layers(document, self.selected_indices())
        self._selection.select_uids(copies)
        self._rebuild()
        return True

    def delete_layer(self) -> None:
        if not self.can_delete_selected():
            return
        # The removal snapshots the layers, so a live tool must land before it.
        self.commit_requested.emit()
        if self.delete_selected():
            self.document_changed.emit()

    def delete_selected(self) -> bool:
        """Remove every selected layer, unless that would remove them all.
        The layer left active afterwards is selected alone."""
        document = self._document
        if document is None or not self.can_delete_selected():
            return False
        if document.layer_groups:
            commands.remove_nodes(document, self.selected_nodes())
        else:
            commands.remove_layers(document, self.selected_indices())
        self._selection.clear()
        self._rebuild()
        return True

    def can_group_selected(self) -> bool:
        document = self._document
        return document is not None and commands.can_group_layers(document, self.selected_nodes())

    def group_selected(self) -> None:
        if not self.can_group_selected():
            return
        self.commit_requested.emit()
        message = commands.group_layers(self._document, self.selected_nodes())
        self._after_group_edit(message)

    def ungroup_active(self) -> None:
        document = self._document
        group = active_group(document) if document is not None else None
        if group is not None:
            self.commit_requested.emit()
            self._after_group_edit(commands.ungroup(document, group.uid))

    def _after_group_edit(self, message: str | None) -> None:
        self._selection.clear()
        self._rebuild()
        self.document_changed.emit()
        if message:
            self.status_message_requested.emit(message)

    def merge_down(self) -> None:
        """Composite the selected layer onto the one below it.

        `Document.merge_down` refuses when the result would not match what is
        on screen: general blend modes are not associative, so an isolated
        pair blends against the wrong backdrop, and a blend mode above can
        magnify the merge's rounding. The refusal is shown rather than
        swallowed: it names a condition the user can fix. It is asked for
        first, so a refused merge leaves a live tool live and records nothing.
        The command checks again: landing the tool writes pixels the rounding
        check reads, and then the tool's content stays as its own undo step.

        Inert while several layers are selected: `merge_selected` is the
        command for those, with its own refusals.
        """
        document = self._document
        if (document is None or document.active_index == 0
                or self.is_multi_selected() or self.selection_has_group()):
            return
        with merge_wait_cursor():
            refusal = document.merge_down_refusal(document.active_index)
        if refusal:
            self._show_merge_down_refusal(refusal)
            return
        # The merged layer is new, so a live tool must land before it.
        self.commit_requested.emit()
        try:
            with merge_wait_cursor():
                commands.merge_down(document, document.active_index)
        except MergeRefused as refused:
            self._show_merge_down_refusal(str(refused))
            return
        self._rebuild()
        self.document_changed.emit()

    def merge_button_clicked(self) -> None:
        """Merge Down with one layer selected, Merge Selected with several."""
        if not self.is_multi_selected():
            self.merge_down()
        elif self.merge_selected():
            self.document_changed.emit()

    def merge_selected(self) -> bool:
        """Merge every selected layer into one, in the top one's place, which
        is then selected alone. False, with nothing done, unless several are
        selected or when the merge refuses (the refusal is shown).

        The refusal is asked for first, so a refused merge leaves a live tool
        live. The second check, inside the command, is load-bearing: landing
        the tool writes pixels and can create an overlap the first one could
        not see, and then the tool's content stays as its own undo step.
        """
        document = self._document
        if document is None or not self.is_multi_selected() or self.selection_has_group():
            return False
        indices = self.selected_indices()
        with merge_wait_cursor():
            reason = merge_refusal(document, indices)
        if reason:
            self._show_merge_refusal(reason)
            return False
        self.commit_requested.emit()
        try:
            with merge_wait_cursor():
                commands.merge_layers(document, indices)
        except MergeRefused as refused:
            self._show_merge_refusal(str(refused))
            return False
        self._selection.clear()
        self._rebuild()
        return True

    def _show_merge_refusal(self, reason: str) -> None:
        from PyQt5.QtWidgets import QMessageBox

        QMessageBox.information(self, "Cannot merge layers", reason)

    def _show_merge_down_refusal(self, reason: str) -> None:
        from PyQt5.QtWidgets import QMessageBox

        QMessageBox.information(self, "Cannot merge down", reason)
