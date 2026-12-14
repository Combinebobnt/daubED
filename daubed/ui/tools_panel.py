"""The Tools dock: which tool the canvas is driving.

**Text-only, one live tool, and every other one present and disabled.** That is
the menu bar's convention applied to a panel: a program whose tool list grows a
row at a time tells the reader nothing about where it is going, while a greyed
row naming what it will do, and why it cannot yet, is a roadmap rather than a
gap. Each disabled row's status tip names what it is waiting for.

**Pan and Zoom rows are optional, hidden by default.** Panning and zooming
work from whatever tool is selected, as *gestures* (middle-drag and the
wheel), which is better than a mode you have to leave. A setting shows the
two rows for anyone who wants them as tools; even then the canvas performs
the gesture, and the tool only declares which one (`Tool.view_gesture`).

**Square icon buttons that flow to the dock's width.** The labels live in the
tooltips. As many squares sit on a line as the dock is wide enough for, fewer
when it is narrowed, more when widened. The dock's width is not this panel's
to set: the Palette and Colours docks below it decide their column's width,
and the squares fill whatever that leaves. The buttons are `QToolButton`s
because a `QPushButton` reserves about 80px for any label.

**A flow layout with height-for-width, not a grid re-counted on resize.** A
grid whose column count follows the width makes that width its own minimum,
so a dock widened once could never be narrowed back. The flow layout's
minimum is one square however many share a line. The window adds its own
floor on top (`set_minimum_columns`), fixed rather than read from the width.

**The panel's contents scroll rather than the window growing with the tool
count.** A tool list taller than the dock used to push the window's minimum
height past its default size. Wrapping the buttons in a `QScrollArea` removes
the dependence on tool count entirely: the window's minimum measured the same
at 10, 11 and 14 rows. The vertical bar shows only when the grid would not fit
without it.
"""

from __future__ import annotations

from PyQt5.QtCore import QEvent, QPoint, QRect, QSize, Qt, pyqtSignal
from PyQt5.QtGui import QFontMetrics, QImage, QPainter, QPalette
from PyQt5.QtWidgets import (
    QButtonGroup,
    QDockWidget,
    QLabel,
    QLayout,
    QScrollArea,
    QSizePolicy,
    QStyle,
    QStyleOptionToolButton,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from daubed.tools import TOOL_CLASSES, TOOL_REGISTRY
from daubed.ui import icons
from daubed.ui.settings import DEFAULT_TOOL_ICON_SIZE as DEFAULT_ICON_SIZE

#: Restored layouts are matched by object name, so this is not cosmetic.
TOOLS_PANEL_OBJECT_NAME = "ToolsPanel"

#: Wider than a single column would need and a fraction of the height, which
#: is the trade this dock wants: it shares the left column with the Palette
#: and Colours docks, and height is what they compete for.
DEFAULT_WIDTH_IN_FONT_HEIGHTS = 8.0

#: The scroll area's minimum height, in font heights, so it travels across
#: DPIs the way `DEFAULT_WIDTH_IN_FONT_HEIGHTS` does. Measured good at 120px
#: at this program's default theme (18px font height); expressed as a
#: multiplier rather than that raw pixel count for the same reason.
SCROLL_MIN_HEIGHT_IN_FONT_HEIGHTS = 6.5

#: The fewest squares to a line the window lets the dock narrow to, with the
#: vertical bar's width always reserved: Large icons with Pan and Zoom shown
#: scroll at the default height, and a bar that reflowed 4 columns to 3 read
#: as the panel breaking.
WINDOW_MINIMUM_COLUMNS = 4

#: `(tool name, icon name, label, status tip)`. The tool name matches
#: `Tool.name` for the one that is built, and is what the window maps to an
#: instance; the icon name is already in `ICON_NAMES`, so a real icon set drops
#: in without touching this list.
#:
#: **Grouped by kind**, not alphabetical and not by arrival: the nine
#: pixel-writing tools (Pencil, Brush, Eraser, Fill, Recolour, Shapes,
#: Line/Curve, Text, Gradient), the picker, the Clone Stamp, the Smudge, the
#: Effect Brush, the Smart Fill Brush, Liquify, the four selection tools,
#: then the two that move content.
#: The Eraser sits third, beside the Brush it shares its shape with, rather
#: than appended after the group: the group itself is what "grouped by kind"
#: means. Shapes, Line/Curve,
#: Text and Gradient sit together as the four that stay live until an
#: explicit commit, so Text and Gradient follow Line/Curve rather than being
#: appended after the group.
#: The Clone Stamp writes pixels too but follows the picker, the other tool
#: that reads from the layer, and the Smudge, which reads the layer as it
#: writes it, follows the Clone Stamp, with the Effect Brush, which reads the
#: layer as it was at the press, after both, and the Smart Fill Brush, which
#: copies from the layer around its stroke, after that. Liquify, which
#: moves the layer's own pixels and paints nothing, closes that run. Spray
#: writes pixels as well but
#: still sits after the content tools, where it was appended, rather than with
#: the first nine. Pan and Zoom close the list as the two that only move the view.
#:
#: **The tools this program ships, and no others.** A tool registered at
#: runtime gets a row generated from its class instead; `rows()` is the whole
#: list and this is its written half. A check that walks a row to resolve its
#: icon wants this list rather than `rows()`, whose generated half names no
#: icon.
TOOL_ROWS = (
    (
        "pencil",
        "tool-pencil",
        "Pencil",
        "Draw single pixels and one-pixel lines. Use Brush for larger strokes.",
    ),
    (
        "brush",
        "tool-brush",
        "Brush",
        "Paint with a soft edge. An indexed image stipples instead of fading.",
    ),
    (
        "eraser",
        "tool-eraser",
        "Eraser",
        "Take alpha out under the dab. An indexed image writes its "
        "transparent index instead.",
    ),
    (
        "fill",
        "tool-fill",
        "Fill",
        "Flood fill the area under the pointer, stopping at the selection. "
        "Hold Shift as you click to fill every matching pixel instead.",
    ),
    (
        "recolour",
        "tool-recolour",
        "Recolour",
        "Swap the colour under the dab for the paint colour, leaving "
        "everything else alone. Hold Shift as you start a stroke to recolour "
        "every match it crosses, not only the clicked patch.",
    ),
    (
        "shapes",
        "tool-shapes",
        "Shapes",
        "Drag out a shape from the picker, outlined or filled. Hold the "
        "Constrain key (Shift by default) for a square box. Stays live until "
        "you press Enter, click Finish, or press Escape to cancel.",
    ),
    (
        "line",
        "tool-line",
        "Line/Curve",
        "Drag a straight line, then bend it into a curve. Stays live until "
        "you press Enter, click Finish, or press Escape to cancel.",
    ),
    (
        "text",
        "tool-text",
        "Text",
        "Click and type: the text appears at the click as you type, and "
        "Ctrl+Return or Finish places it. Escape stops typing; then drag or "
        "arrow-key it into place, and Enter lands it or a second Escape "
        "cancels. Clicking away from it lands it and starts a new one there. "
        "Double-click it to change the wording.",
    ),
    (
        "gradient",
        "tool-gradient",
        "Gradient",
        "Drag a two-point gradient across five shapes. An indexed image "
        "stipples between the two endpoint indices instead of blending. "
        "Stays live until you press Enter, click Finish, or press Escape.",
    ),
    (
        "eyedropper",
        "tool-eyedropper",
        "Picker",
        "Pick the colour under the pointer off the active layer.",
    ),
    (
        "clone",
        "tool-clone",
        "Clone Stamp",
        "Ctrl+click to set a source, then paint to copy from it.",
    ),
    (
        "smudge",
        "tool-smudge",
        "Smudge",
        "Drag to pull the colours under the brush along the stroke.",
    ),
    (
        "effect_brush",
        "tool-effect-brush",
        "Effect Brush",
        "Paint an adjustment or effect on with a brush, at its current settings.",
    ),
    (
        "smart_fill_brush",
        "tool-smart-fill-brush",
        "Smart Fill Brush",
        "Paint over a spot; when you let go it is filled with patches copied "
        "from around it.",
    ),
    (
        "liquify",
        "tool-liquify",
        "Liquify",
        "Push, twirl, pucker and bloat the pixels under the brush. Enter lands "
        "the strokes; Escape discards them.",
    ),
    (
        "select",
        "tool-select",
        "Select",
        "Drag a rectangle to select. Click to clear the selection.",
    ),
    (
        "ellipse",
        "tool-ellipse",
        "Ellipse",
        "Drag a box to select the ellipse inside it. Hold the Constrain key "
        "(Shift by default) for a circle.",
    ),
    (
        "lasso",
        "tool-lasso",
        "Lasso",
        "Draw a freehand outline to select. It closes when you let go.",
    ),
    (
        "wand",
        "tool-wand",
        "Wand",
        "Select the matching pixels around the one you click, on the active "
        "layer. Hold Shift as you click to select every match in the layer.",
    ),
    (
        "move",
        "tool-move",
        "Move Selection",
        "Drag the selected pixels, a handle to resize them, or the right "
        "mouse button to rotate. They stay floating until you press Enter or "
        "pick another tool.",
    ),
    (
        "bounds",
        "tool-bounds",
        "Move Bounds",
        "Drag the selection outline to move it, a handle to resize, or the "
        "right mouse button to rotate. The pixels stay where they are.",
    ),
    (
        "spray",
        "tool-spray",
        "Spray",
        "Hold still to build density. Dwelling paints, not travel.",
    ),
    (
        "pan",
        "tool-pan",
        "Pan",
        "Drag to move the view. Middle-drag does this from any tool.",
    ),
    (
        "zoom",
        "tool-zoom",
        "Zoom",
        "Click to zoom in, right-click to zoom out, or drag a box to zoom to "
        "it. Ctrl+wheel zooms from any tool.",
    ),
)


class SquareToolButton(QToolButton):
    """An icon-only tool button whose size hint is a square.

    A plain icon-only `QToolButton` hints one pixel wider than tall (24x23 at
    a 16px icon), and a grid cell stretched it to fill the cell besides. The
    side comes from Qt's own hint, so it follows `setIconSize` with no
    re-issue.

    **The shorter side, not the longer.** Squaring up to the width costs 1px
    per line of buttons, where squaring down to the height leaves every line
    exactly as tall as an unsquared button.
    """

    def __init__(self, parent=None, *, icon_name: str | None = None) -> None:
        self._icon_name = icon_name
        super().__init__(parent)
        self.reload_icon()

    def reload_icon(self) -> None:
        if self._icon_name is not None:
            option = QStyleOptionToolButton()
            self.initStyleOption(option)
            palette = option.palette
            if palette.currentColorGroup() == QPalette.Disabled:
                palette.setCurrentColorGroup(QPalette.Active)
            option.palette = palette
            face = palette.color(QPalette.Button)
            # Fusion paints the checked interior darker than Button. Sample its
            # panel primitive, not Highlight or a copy of Qt's colour formula.
            image = QImage(32, 32, QImage.Format_RGB32)
            image.fill(face)
            option.rect = image.rect()
            option.state = QStyle.State_Enabled | QStyle.State_On
            painter = QPainter(image)
            self.style().drawPrimitive(QStyle.PE_PanelButtonTool, option, painter, self)
            painter.end()
            self.setIcon(
                icons.provider().tool_icon(
                    self._icon_name,
                    palette.color(QPalette.ButtonText),
                    face,
                    image.pixelColor(16, 16),
                )
            )

    def event(self, event) -> bool:
        handled = super().event(event)
        if event.type() in (QEvent.PaletteChange, QEvent.StyleChange, QEvent.WindowActivate,
                            QEvent.WindowDeactivate, QEvent.EnabledChange):
            self.reload_icon()
        return handled

    def sizeHint(self) -> QSize:
        hint = super().sizeHint()
        side = min(hint.width(), hint.height())
        return QSize(side, side)

    def minimumSizeHint(self) -> QSize:
        return self.sizeHint()


class _ToolFlowLayout(QLayout):
    """Squares packed left to right, wrapping at whatever width it is given.

    **Every answer is a function of the width passed in**, never of this
    layout's own geometry or its parent's width: a hint read back from the
    width it produced can only ever grow. `setGeometry` and `heightForWidth`
    share `_do_layout`, so where a square lands and how tall the flow claims
    to be cannot disagree.
    """

    def __init__(self) -> None:
        super().__init__()
        self._items: list = []
        #: Items that sit on a line of their own, at their own hinted width.
        self._full_row: set[int] = set()

    def addItem(self, item) -> None:
        self._items.append(item)

    def add_full_row(self, widget: QWidget) -> None:
        self.addWidget(widget)
        self._full_row.add(id(self._items[-1]))

    def count(self) -> int:
        return len(self._items)

    def itemAt(self, index: int):
        if 0 <= index < len(self._items):
            return self._items[index]
        return None

    def takeAt(self, index: int):
        if 0 <= index < len(self._items):
            item = self._items.pop(index)
            self._full_row.discard(id(item))
            return item
        return None

    def expandingDirections(self) -> Qt.Orientations:
        return Qt.Orientations()

    def hasHeightForWidth(self) -> bool:
        return True

    def heightForWidth(self, width: int) -> int:
        return self._do_layout(QRect(0, 0, width, 0), test_only=True)

    def height_for_width_at(self, width: int, side: int) -> int:
        """`heightForWidth` as if every square were `side` pixels."""
        return self._do_layout(QRect(0, 0, width, 0), test_only=True, side=side)

    def setGeometry(self, rect: QRect) -> None:
        super().setGeometry(rect)
        self._do_layout(rect, test_only=False)

    def minimumSize(self) -> QSize:
        size = QSize()
        for item in self._items:
            if not item.isEmpty():
                size = size.expandedTo(item.minimumSize())
        left, top, right, bottom = self.getContentsMargins()
        return size + QSize(left + right, top + bottom)

    def sizeHint(self) -> QSize:
        width = self.minimumSize().width()
        return QSize(width, self.heightForWidth(width))

    def _spacing(self, pixel_metric: QStyle.PixelMetric) -> int:
        if self.spacing() >= 0:
            return self.spacing()
        parent = self.parent()
        if isinstance(parent, QWidget):
            return parent.style().pixelMetric(pixel_metric, None, parent)
        if isinstance(parent, QLayout):
            return parent.spacing()
        return 0

    def _do_layout(
        self, rect: QRect, test_only: bool, side: int | None = None
    ) -> int:
        """Place every item inside `rect` (unless `test_only`); return the
        height used, margins included. `side` overrides the squares' hint."""
        left, top, right, bottom = self.getContentsMargins()
        area = rect.adjusted(left, top, -right, -bottom)
        h_space = self._spacing(QStyle.PM_LayoutHorizontalSpacing)
        v_space = self._spacing(QStyle.PM_LayoutVerticalSpacing)
        x, y = area.x(), area.y()
        line_height = 0
        for item in self._items:
            if item.isEmpty():
                # A hidden button (Pan and Zoom while the setting is off)
                # takes no square, or the flow would leave a blank one.
                continue
            full_row = id(item) in self._full_row
            hint = (
                item.sizeHint() if side is None or full_row else QSize(side, side)
            )
            # Never wrap an empty line: a width under one square still places
            # one per line rather than none.
            starts_line = x == area.x()
            if not starts_line and (
                full_row or x + hint.width() > area.x() + area.width()
            ):
                x = area.x()
                y += line_height + v_space
                line_height = 0
            if not test_only:
                item.setGeometry(QRect(QPoint(x, y), hint))
            line_height = max(line_height, hint.height())
            x += hint.width() + h_space
            if full_row:
                x = area.x()
                y += line_height + v_space
                line_height = 0
        if x == area.x() and line_height == 0 and self._items:
            # Ended on a full-row break: take back the spacing it added.
            y -= v_space
        else:
            y += line_height
        return y - rect.y() + bottom


class _ToolScrollArea(QScrollArea):
    """Left to `ScrollBarAsNeeded`, a grid sized between its bar-free and
    bar-showing wraps keeps whichever bar state it arrived in, so a bar once
    shown narrows the grid enough to keep itself with nothing to scroll; this
    decides the bar from the bar-free wrap instead.

    The bar-free width is `width()` itself because this area has no frame, no
    horizontal bar and no viewport margins.
    """

    def _update_bar_policy(self) -> None:
        contents = self.widget()
        if contents is None:
            return
        # Both inputs are this area's own geometry, which the bar never moves.
        fits = contents.heightForWidth(self.width()) <= self.height()
        policy = Qt.ScrollBarAlwaysOff if fits else Qt.ScrollBarAsNeeded
        if self.verticalScrollBarPolicy() != policy:
            self.setVerticalScrollBarPolicy(policy)

    def resizeEvent(self, event) -> None:
        self._update_bar_policy()
        super().resizeEvent(event)

    def eventFilter(self, obj, event) -> bool:
        # An icon size change or a rewrapped note moves the wrap at a fixed size.
        if obj is self.widget() and event.type() == QEvent.LayoutRequest:
            self._update_bar_policy()
        return super().eventFilter(obj, event)


def rows() -> tuple[tuple[str, str | None, str, str], ...]:
    """Every row the panel offers: the written ones, then one per addon tool.

    **The hand-written rows come first and unchanged**, so the order the
    builtins are offered in, and the wording of their labels and tips, stay a
    decision made here rather than whatever the registry happens to hold.
    Addon rows follow in registration order, which `Registry.addon_names()`
    guarantees, and which is filesystem order made deterministic rather than a
    considered order: renaming an addon file reorders the panel with no other
    explanation.

    **An addon row carries `None` where a builtin names an icon.** The icon
    vocabulary is deliberately closed, so that a name outside it raises rather
    than rendering as a blank square indistinguishable from the text-only
    default this program ships. A tool that arrived at runtime cannot be in a
    vocabulary fixed at build time, and the panel is text-only, so the row
    says "no icon" rather than naming one nothing can resolve. Anything
    walking these rows to resolve an icon must therefore skip a `None`.

    A generated row's label and tip come off the class, which is why the
    registry refuses a tool arriving after the seal without them: a row is
    built here with no opportunity to ask again.
    """
    generated = tuple(
        (name, None, TOOL_CLASSES[name].title, TOOL_CLASSES[name].status_tip)
        for name in TOOL_REGISTRY.addon_names()
    )
    return TOOL_ROWS + generated


def builtin_tools() -> tuple[str, ...]:
    """The tools this program ships, which is what `TOOL_ROWS` describes.

    Separate from `built_tools()` below because the two answer different
    questions and only agree while no addon is loaded. Completeness checks
    that are decision records about this build (every row is built, every
    shipped tool has a written row) want this one; a check about the panel
    offering exactly what the registry holds wants the other, or it would
    report an addon as a defect.
    """
    return TOOL_REGISTRY.builtin_names()


def built_tools() -> tuple[str, ...]:
    """The tools that actually exist. Everything else in `TOOL_ROWS` is
    disabled.

    **Derived from the registry rather than written out.** This used to be a
    literal tuple, described as "one list, used twice", which it was not: the
    window kept its own name-to-class dict, and the two agreed only because
    there was one tool in them. Adding three at once is exactly when that
    drifts, and the failure mode is a row that can be clicked and installs
    nothing, because the window's lookup returns early on a name it does not
    know. Now there is genuinely one list, in `daubed.tools`.

    **A function rather than a module constant**, because a constant is a
    snapshot of whatever the registry held at import. A panel is still built
    from one snapshot, taken in its own `__init__`; see `ToolsPanel._built`
    for why that one is deliberate.
    """
    return tuple(TOOL_CLASSES)


class ToolsPanel(QDockWidget):
    """The tool list. Receives a document; never loads or owns one."""

    #: A built tool was chosen, by `Tool.name`.
    tool_chosen = pyqtSignal(str)

    #: Declared so the window can wire every panel the same way, and left
    #: unemitted: choosing a tool changes no document state.
    document_changed = pyqtSignal()

    def __init__(self, parent=None) -> None:
        super().__init__("Tools", parent)
        self.setObjectName(TOOLS_PANEL_OBJECT_NAME)

        self._document = None
        self.buttons: dict[str, QToolButton] = {}

        #: Each row's icon name, or `None` for a generated addon row. The
        #: re-issue path walks this rather than `rows()`, so an addon
        #: registered after this panel was built cannot make it look up a
        #: name the closed vocabulary raises on.
        self._icon_names: dict[str, str | None] = {}

        #: Each row's label, put in front of an icon-only row's tooltip: the
        #: button has nowhere else to say what tool it is.
        self.labels: dict[str, str] = {}

        #: The icon size the buttons are drawn at. Set before the buttons are
        #: built, because a `QToolButton` sizes itself from it.
        self._icon_size = DEFAULT_ICON_SIZE

        #: The width floor in squares, or None for the flow's own one-square
        #: minimum; the window sets it (`set_minimum_columns`).
        self._minimum_columns: int | None = None

        #: The built-tool list this panel's buttons were made from, snapshotted
        #: rather than re-read. `set_document` walks it to index `self.buttons`,
        #: so a name that arrived after those buttons were built would raise a
        #: KeyError there: the snapshot is what keeps the two in step.
        #:
        #: **Both sides have to be taken from the same moment**, which is why
        #: the buttons below are built from `rows()` rather than from the
        #: written rows alone. A registry-derived snapshot walked against a
        #: hand-written button set is the same KeyError with an extra step,
        #: and it lands in the constructor, so it is a startup with a
        #: traceback and no window rather than a panel that misbehaves.
        self._built = built_tools()

        #: A built tool's row tip, snapshotted alongside `self._built` for the
        #: same reason: `set_document` reads this to restore a row's tip once
        #: `Tool.availability` stops refusing it.
        self._base_tips: dict[str, str] = {
            name: tip for name, _icon, _label, tip in rows() if name in self._built
        }

        #: The key text the window last handed `set_key_suffix` per row, kept
        #: here so a tip this panel rewrites (a refusal, an un-refusal) gets
        #: its key back without waiting for the next rebinding.
        self._key_suffixes: dict[str, str] = {}

        #: Which built tools `set_document` has most recently refused, and
        #: why. Only these get their tip touched on the next call: see that
        #: method's own docstring for why every other row's tip is left
        #: alone.
        self._refused_tips: dict[str, str] = {}

        self.group = QButtonGroup(self)
        self.group.setExclusive(True)

        flow = _ToolFlowLayout()
        for name, icon_name, label, tip in rows():
            if icon_name is None:
                # A generated addon row names no icon, so it stays a text
                # button sized to fit its label, on a line of its own: among
                # the squares it would push the ones after it out of step.
                # Accepted deliberately: the alternative is a blank square,
                # which the closed vocabulary exists to prevent.
                button = QToolButton()
                button.setToolButtonStyle(Qt.ToolButtonTextOnly)
                button.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
                flow.add_full_row(button)
            else:
                button = SquareToolButton(icon_name=icon_name)
                button.setIconSize(QSize(self._icon_size, self._icon_size))
                button.setToolButtonStyle(Qt.ToolButtonIconOnly)
                button.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
                flow.addWidget(button)
            button.setText(label)
            self._icon_names[name] = icon_name
            self.labels[name] = label
            button.setCheckable(True)
            button.setStatusTip(tip)
            button.setToolTip(self.tooltip_for(name, tip))
            if name in self._built:
                button.clicked.connect(
                    lambda _checked=False, chosen=name: self.tool_chosen.emit(chosen)
                )
                # Only built tools join the exclusive group. The group is what
                # makes "one tool is active" true of the widgets rather than
                # merely intended, and a row that can never be active has no
                # business in it.
                self.group.addButton(button)
            else:
                button.setEnabled(False)
            self.buttons[name] = button

        body = QVBoxLayout()
        body.addLayout(flow)
        self.note = QLabel()
        self.note.setWordWrap(True)
        body.addWidget(self.note)
        body.addStretch(1)

        contents = QWidget()
        contents.setLayout(body)
        # No bottom margin: the stretch above already leaves space there, and
        # the 9px is what made Large icons scroll at the 800px default window.
        margins = body.contentsMargins()
        margins.setBottom(0)
        body.setContentsMargins(margins)

        # Scrolled rather than sized to fit every row, so the window's minimum
        # height stops depending on the tool count: see the module docstring.
        scroll = _ToolScrollArea()
        scroll.setWidget(contents)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setFrameShape(QScrollArea.NoFrame)
        font_height = QFontMetrics(self.font()).height()
        scroll.setMinimumHeight(
            round(SCROLL_MIN_HEIGHT_IN_FONT_HEIGHTS * font_height)
        )
        # `QAbstractScrollArea` defaults to `StrongFocus`, which would add a
        # Tab stop in front of a panel of `QToolButton`s.
        scroll.setFocusPolicy(Qt.NoFocus)
        self.setWidget(scroll)

        self.set_document(None)

    def tooltip_for(self, name: str, text: str) -> str:
        """`text` with the tool's name in front of it, on an icon-only row.

        An icon-only button shows no label anywhere, so without this a user
        who cannot place a glyph has no way to learn what the tool is called,
        and therefore no way to look it up in the help or the keybind editor.
        A text row already says its name on its face, so prefixing it there
        would just read as a stutter.

        Every path that writes a tooltip goes through here, including the
        availability refusal in `set_document` and the key suffix
        `set_key_suffix` stores: one of them skipping it is a row that silently loses its
        name at the moment it is greyed out.
        """
        if self._icon_names.get(name) is None:
            return text
        return f"{self.labels[name]}. {text}"

    def set_key_suffix(self, name: str, suffix: str) -> None:
        """Append `suffix` (the bound key, already formatted) to `name`'s tip.

        Held by the panel rather than written into the tooltip by the caller,
        because `set_document` rewrites a refused row's tip and has no way to
        rebuild a suffix it was never told: the Eraser used to come back from
        a refusal without its key until the next rebinding.
        """
        self._key_suffixes[name] = suffix
        self._refresh_tooltip(name)

    def _refresh_tooltip(self, name: str) -> None:
        button = self.buttons[name]
        # A refused row's action is disabled too, so its key would do nothing.
        suffix = "" if name in self._refused_tips else self._key_suffixes.get(name, "")
        button.setToolTip(self.tooltip_for(name, button.statusTip()) + suffix)

    def icon_size(self) -> int:
        return self._icon_size

    def set_view_tools_visible(self, visible: bool) -> None:
        """Show or hide the optional Pan and Zoom buttons.

        Hidden rather than disabled: a greyed row says "waiting for
        something", and these wait for nothing but the setting. Visibility is
        a separate axis from the enabled state `set_document` keeps, so a
        later show finds them in the right state.
        """
        from daubed.tools.view import VIEW_TOOL_NAMES

        for name in VIEW_TOOL_NAMES:
            button = self.buttons.get(name)
            if button is not None:
                button.setVisible(bool(visible))

    def set_icon_size(self, px: int) -> None:
        """Redraw the buttons at `px`.

        Only the rows that have an icon: a text addon row has no icon size to
        set, and giving it one would reserve empty space beside its label.
        """
        self._icon_size = px
        size = QSize(px, px)
        for name, button in self.buttons.items():
            if self._icon_names.get(name) is not None:
                button.setIconSize(size)
        self._apply_minimum_columns()

    def set_minimum_columns(self, columns: int | None) -> None:
        """Keep the dock wide enough for `columns` squares to a line beside
        the vertical bar, at the current icon size; None lifts the floor.

        **The bar's width is reserved whether it shows or not.** Whether it
        shows depends on the width this sets, and a minimum read back from
        its own output is the layout that grows when touched.

        Left to the window rather than built in: the flow's one-square
        minimum is what lets a bare panel narrow freely, and the window is
        what decides how narrow its left column may go.
        """
        self._minimum_columns = columns
        self._apply_minimum_columns()

    def _first_square(self) -> QToolButton | None:
        return next(
            (button for name, button in self.buttons.items()
             if self._icon_names.get(name) is not None),
            None,
        )

    def height_to_fit(self, icon_size: int) -> int:
        """The dock height at which the buttons, drawn at `icon_size`, leave
        nothing to scroll at the current width and note.

        Computed rather than measured by redrawing: a square's side is its
        icon plus a frame that does not change with the icon's size.
        """
        scroll = self.widget()
        contents = scroll.widget()
        current = contents.heightForWidth(scroll.width())
        square = self._first_square()
        if square is None:
            return self.height() - scroll.height() + current
        body = contents.layout()
        flow = body.itemAt(0).layout()
        margins = body.contentsMargins()
        flow_width = scroll.width() - margins.left() - margins.right()
        side = square.sizeHint().width() - self._icon_size + icon_size
        return (
            self.height() - scroll.height() + current
            - flow.heightForWidth(flow_width)
            + flow.height_for_width_at(flow_width, side)
        )

    def _apply_minimum_columns(self) -> None:
        scroll = self.widget()
        if self._minimum_columns is None:
            scroll.setMinimumWidth(0)
            return
        square = self._first_square()
        if square is None:
            return
        columns = self._minimum_columns
        body = scroll.widget().layout()
        flow = body.itemAt(0).layout()
        spacing = flow._spacing(QStyle.PM_LayoutHorizontalSpacing)
        outer, inner = body.contentsMargins(), flow.contentsMargins()
        scroll.setMinimumWidth(
            outer.left() + outer.right() + inner.left() + inner.right()
            + columns * square.sizeHint().width() + (columns - 1) * spacing
            + scroll.verticalScrollBar().sizeHint().width()
        )

    def reload_icons(self) -> None:
        """Re-issue every row's icon after the palette changed.

        Setting the same size again is not redundant: the button's own size
        hint is recomputed from the icon, so a row whose icon object was
        replaced needs its layout nudged the same way a resize does.
        """
        size = QSize(self._icon_size, self._icon_size)
        for button in self.buttons.values():
            if isinstance(button, SquareToolButton):
                button.reload_icon()
                button.setIconSize(size)
        self._apply_minimum_columns()

    @property
    def document(self):
        return self._document

    @property
    def selected_tool(self) -> str | None:
        for name, button in self.buttons.items():
            if button.isChecked():
                return name
        return None

    def set_selected(self, name: str) -> None:
        """Show `name` as the active tool, without emitting.

        The window sets the tool at startup, so the panel has to be able to
        follow a choice it did not make - and echoing it back would run the
        selection twice.
        """
        button = self.buttons.get(name)
        if button is None:
            return
        blocked = button.blockSignals(True)
        button.setChecked(True)
        button.blockSignals(blocked)

    def set_document(self, document) -> None:
        """Enable the built tools once there is something to draw on.

        An enabled tool with no document is the same defect as a menu
        advertising an unbuilt feature, one scope smaller.

        **With a document open, a tool also has to answer its own
        `availability`.** The Eraser is the first tool this program ships
        that can refuse a document outright (an indexed palette with no
        transparent index), and a row left enabled through that refusal
        would click and silently do nothing, the same defect one scope
        smaller again.

        **A button's tip is touched only while `_refused_tips` names it**, so
        a document swap leaves every other row alone. A row it does rewrite
        keeps the key suffix `set_key_suffix` last stored.
        """
        self._document = document
        for name in self._built:
            button = self.buttons[name]
            if document is None:
                button.setEnabled(False)
                continue
            availability = TOOL_CLASSES[name].availability(document)
            button.setEnabled(availability.enabled)
            if not availability.enabled:
                self._refused_tips[name] = availability.reason
                button.setStatusTip(availability.reason)
                self._refresh_tooltip(name)
            elif self._refused_tips.pop(name, None) is not None:
                button.setStatusTip(self._base_tips[name])
                self._refresh_tooltip(name)
        self.note.setText(
            "No image open." if document is None else ""
        )
