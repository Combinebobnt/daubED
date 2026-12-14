"""The tool-options strip: the second toolbar row, holding the active tool's
own settings.

The main toolbar row is not here. It lives with the actions it shares with the
menus, since sharing the QAction objects is what stops a button, a menu item
and a shortcut from disagreeing, and splitting them across modules would only
give that seam somewhere to break.

**The strip owns no values.** Every edit calls `tool.set_option` and every
rebuild reads back from the tool, so there is exactly one copy of a brush
size in the program. A strip that cached its own would be a second model,
and the two would disagree for whichever tool the user had not looked at
recently.

**An unbuilt option is shown, disabled, carrying its reason** - the same
treatment the Adjustments menu gives Curves and its neighbours. Hiding it
would make a deliberate refusal look like an oversight, and a spin box that
stored a value nothing reads would be worse than either.

**Each option's label and field are one toolbar item.** When the strip is
wider than the window, Qt's overflow chevron folds items one at a time, so
two separate items could fold apart and leave a bare label with no field.

**An option `group` is one strip item too.** Its first option renders as
itself, and the rest of the group sit in a popup behind a small button inside
that same item, so the chevron folds the option and its button together. The
popup's fields are built by the same `_field_for` and join `fields`, so
greying, tips and `refresh` reach them exactly as they reach the strip's own.
When the popup's first option is a `BoolOption` the button carries its label
and shows checked while it is on: the switch that decides what the popup
does is visible without opening it.

**`OptionSpinBox`, `OptionComboBox` and the widget-building logic itself live
in `ui/option_fields.py`**, not here: `ui/operation_dialog.py` renders the
same schema kind and needs the same two widgets with the same two behaviours,
and this module re-exports them so every existing import site is unchanged.

**Two modes for a strip wider than the window.** Wrap (the window's default)
puts every item into one `_WrapBox` whose flow layout breaks onto more rows,
so the strip grows taller and pushes the bands below it down. Fold is plain
`QToolBar` behaviour: items that do not fit go behind the extension chevron.
The chevron's own expanded state was not reused for wrapping because Qt lays
it out raised *over* the bands below, which is the overlay wrap exists to
avoid. Wrap applies only while the strip is docked horizontally: docked
vertically there is no row to wrap, and floating, its width would come from
its own hint, so it folds in both cases.

Whatever changes the bands here must re-run `tools/chrome_density.py`: this
strip is the fourth band, and the harness finds it by object name. It stays
one band however many rows it wraps onto.
"""

from __future__ import annotations

from PyQt5.QtCore import QEvent, QObject, QRect, QSize, Qt, pyqtSignal, pyqtSlot
from PyQt5.QtGui import QPainter, QPalette
from PyQt5.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLayout,
    QMenu,
    QPushButton,
    QSizePolicy,
    QStyle,
    QStyleOption,
    QStyleOptionComboBox,
    QStylePainter,
    QToolBar,
    QToolButton,
    QWidget,
    QWidgetAction,
)

from daubed.core.options import BoolOption
from daubed.ui.option_fields import (
    OptionComboBox,
    OptionSliderField,
    OptionSpinBox,
    field_for_option,
)

#: `saveState` skips any toolbar without an object name, and warns to stderr
#: where nobody reads it, so the layout would silently fail to persist. The
#: density harness also finds this band by name rather than by position.
OPTIONS_STRIP_OBJECT_NAME = "ToolOptionsStrip"

#: Shown when no tool is active. The strip is a chrome band, and the density
#: cross-check requires a band Qt reports to be a band that actually paints -
#: an empty toolbar row reads to it as geometry that is a fiction.
NO_TOOL_TEXT = "No tool"

#: Shown for a tool that declares no options.
NO_OPTIONS_TEXT = "no options"

#: The permanent live-until-Finish affordance. Present for every tool, since
#: `is_live` answers "is there content outstanding right now", not "can this
#: tool ever go live"; only the button's *enabled* state says which.
FINISH_BUTTON_TEXT = "Finish"
FINISH_BUTTON_OBJECT_NAME = "ToolOptionsFinishButton"

#: A slider's fixed width in this strip, in pixels. Fixed rather than
#: stretching, since an expanding slider took all the strip's spare width.
STRIP_SLIDER_WIDTH = 96

#: Pixels between one option's field and the next option's label. The
#: toolbar's own item spacing (3px themed) read as one run of controls rather
#: than separate options. One-row widths measured 2026-11-24 (Recolour
#: 2026-11-25, after Shading), themed, xcb / offscreen: Recolour 1604 / 2017,
#: Brush 1121 / 1396, Eraser 974 / 1210, Text 859 / 1022. Recolour
#: re-measured 2026-12-04 offscreen only: 2111 before Shift from, 2358 with
#: it; xcb not re-measured (still two rows at 1100px). So in fold mode Brush
#: and Recolour already fold at the default 1100px window on a real desktop.
OPTION_GAP = 10

#: A closed strip combo's widest, in pixels. Text's Font combo otherwise
#: sizes to the longest installed family (307px on one machine); the popup
#: still opens at full width, and the closed text elides rather than clips.
#: Strip-only, since dialogs have the room.
STRIP_COMBO_MAX_WIDTH = 180

#: Each option's label+field container is named this plus the option name.
OPTION_PAIR_OBJECT_NAME_PREFIX = "ToolOption_"

#: A group's popup button is named this plus the group name.
OPTION_GROUP_OBJECT_NAME_PREFIX = "ToolOptionGroup_"

#: The item holding a tool's command button (`Tool.strip_commands`) is named
#: this plus the command id.
OPTION_COMMAND_OBJECT_NAME_PREFIX = "ToolOptionCommand_"


def strip_items(schema) -> list[tuple[object, tuple]]:
    """`schema` as the strip lays it out: one `(option, popup_options)` per
    strip item, in schema order.

    An ungrouped option is its own item with an empty popup. A group's first
    option is its item, and every later member of that group, adjacent or
    not, goes into its popup. Qt-free, so tests can ask what the strip will
    show without building it.
    """
    items: list[tuple[object, list]] = []
    faces: dict[str, list] = {}
    for option in schema:
        group = getattr(option, "group", "")
        if group in faces:
            faces[group].append(option)
            continue
        popup: list = []
        items.append((option, popup))
        if group:
            faces[group] = popup
    return [(option, tuple(popup)) for option, popup in items]


class _GroupButton(QToolButton):
    """A group's popup button. Its checked state is a display of the popup's
    switch, set from the tool, never toggled by clicking: a click only opens
    the popup, and the checkbox inside is what changes the value."""

    def nextCheckState(self) -> None:
        pass


class _GroupPanel(QWidget):
    """A group's popup contents.

    Takes the clicks its children leave, or the menu would treat a click on a
    label or a gap as choosing the action and close itself under the pointer.

    Keeps Tab inside itself. A child's Tab asks its parent for the next
    widget, and left alone that question reaches `QMenu.focusNextPrevChild`,
    which hands focus to the menu: a keyboard user could reach only the first
    field. Here it walks Qt's own focus chain, keeping to this panel and
    wrapping at its ends.
    """

    def mousePressEvent(self, event) -> None:
        event.accept()

    def mouseReleaseEvent(self, event) -> None:
        event.accept()

    def focusNextPrevChild(self, next: bool) -> bool:
        start = QApplication.focusWidget()
        if start is None or not self.isAncestorOf(start):
            return super().focusNextPrevChild(next)
        widget = start
        while True:
            widget = widget.nextInFocusChain() if next else widget.previousInFocusChain()
            if widget is start:
                return True
            if (
                self.isAncestorOf(widget)
                and widget.focusPolicy() & Qt.TabFocus
                and widget.focusProxy() is None
                and widget.isEnabled()
                and widget.isVisibleTo(self)
            ):
                widget.setFocus(Qt.TabFocusReason if next else Qt.BacktabFocusReason)
                return True


class _ElideClosedText(QObject):
    """Paints a capped combo's closed text elided with "…" instead of clipped.

    Qt draws a closed combo's label with a plain `drawItemText` into the edit
    field, so text wider than `STRIP_COMBO_MAX_WIDTH` loses its tail mid-letter
    and reads as a misspelt name rather than a long one. This repeats
    `QComboBox::paintEvent` with only the label's text elided, so the frame,
    arrow and popup stay Qt's own. A filter rather than a subclass, since
    `field_for_option` builds the combo and dialogs, which are not capped,
    share it.
    """

    def eventFilter(self, combo, event) -> bool:
        if event.type() != QEvent.Paint or combo.isEditable():
            return False
        painter = QStylePainter(combo)
        painter.setPen(combo.palette().color(QPalette.Text))
        option = QStyleOptionComboBox()
        combo.initStyleOption(option)
        painter.drawComplexControl(QStyle.CC_ComboBox, option)
        field = combo.style().subControlRect(
            QStyle.CC_ComboBox, option, QStyle.SC_ComboBoxEditField, combo
        )
        # The label is drawn 1px in from each side of the edit field, and
        # further in by the icon's width when the entry has one.
        room = field.width() - 2
        if not option.currentIcon.isNull():
            room -= option.iconSize.width() + 4
        option.currentText = combo.fontMetrics().elidedText(
            option.currentText, Qt.ElideRight, room
        )
        painter.drawControl(QStyle.CE_ComboBoxLabel, option)
        return True


class _StripSeparator(QWidget):
    """A toolbar separator that can sit in a layout.

    A `QToolBar` separator is an action, so wrap mode needs a widget instead.
    It paints the same style primitive `QToolBar`'s own separator does, so a
    one-row wrap strip looks like a fold strip.
    """

    def __init__(self, extent: int) -> None:
        super().__init__()
        self._extent = extent
        self.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Minimum)

    def sizeHint(self) -> QSize:
        return QSize(self._extent, self._extent)

    def paintEvent(self, event) -> None:
        option = QStyleOption()
        option.initFrom(self)
        option.state |= QStyle.State_Horizontal
        painter = QPainter(self)
        self.style().drawPrimitive(
            QStyle.PE_IndicatorToolBarSeparator, option, painter, self.parentWidget()
        )


class _OptionFlowLayout(QLayout):
    """The wrap-mode strip's items, left to right, breaking onto more rows.

    **Every answer is a function of the width passed in**, never of this
    layout's own geometry, the same contract `tools_panel._ToolFlowLayout`
    states: a hint read back from the width it produced can only grow.
    `setGeometry` and `heightForWidth` share `_rows`, so where an item lands
    and how tall the flow claims to be cannot disagree.

    Items sit `spacing` apart, as `QToolBar` spaces them, except two option
    pairs side by side, which sit `OPTION_GAP` apart (in fold mode the pair
    carries that as a left margin, which here would indent a row). Rows 2+
    start at a hanging indent, the x of the first option pair, so wrapped
    options sit under the options rather than under the tool's title. A
    separator stays on the row of the item after it, and at a row start it
    collapses to nothing rather than open the row with a divider.

    **`minimumSize` is the indent plus the widest item after it.** That is
    far under the window's minimum width today. Should a future option make
    it exceed that, drop the indent rather than raise the window's minimum.
    """

    PLAIN, PAIR, SEPARATOR = range(3)

    def __init__(self, spacing: int) -> None:
        super().__init__()
        self._items: list = []
        self._kinds: list[int] = []
        self._gap = spacing
        self.setContentsMargins(0, 0, 0, 0)

    def add(self, widget: QWidget, kind: int = PLAIN) -> None:
        self.addWidget(widget)
        self._kinds[-1] = kind

    def addItem(self, item) -> None:
        self._items.append(item)
        self._kinds.append(self.PLAIN)

    def count(self) -> int:
        return len(self._items)

    def itemAt(self, index: int):
        if 0 <= index < len(self._items):
            return self._items[index]
        return None

    def takeAt(self, index: int):
        if 0 <= index < len(self._items):
            del self._kinds[index]
            return self._items.pop(index)
        return None

    def expandingDirections(self) -> Qt.Orientations:
        return Qt.Orientations()

    def hasHeightForWidth(self) -> bool:
        return True

    def heightForWidth(self, width: int) -> int:
        rows = self._rows(width)
        return sum(height for height, _ in rows) + self._gap * (len(rows) - 1)

    def setGeometry(self, rect: QRect) -> None:
        super().setGeometry(rect)
        rows = self._rows(rect.width())
        # A separator skipped at a row start would otherwise keep painting
        # wherever the last pass put it.
        shown = {index for _height, placed in rows for index, _x, _w in placed}
        for index, kind in enumerate(self._kinds):
            if kind == self.SEPARATOR and index not in shown:
                self._items[index].setGeometry(QRect(rect.x(), rect.y(), 0, 0))
        y = rect.y()
        for height, placed in rows:
            for index, x, width in placed:
                item = self._items[index]
                if self._kinds[index] == self.SEPARATOR:
                    item.setGeometry(QRect(rect.x() + x, y, width, height))
                    continue
                hint = item.sizeHint()
                top = y + (height - hint.height()) // 2
                item.setGeometry(QRect(rect.x() + x, top, width, hint.height()))
            y += height + self._gap

    def sizeHint(self) -> QSize:
        return QSize(self.one_row_width(), self.heightForWidth(self.one_row_width()))

    def minimumSize(self) -> QSize:
        indent = self._indent()
        widest = 0
        for index, item in enumerate(self._items):
            width = item.sizeHint().width()
            if self._kinds[index] == self.SEPARATOR:
                continue
            widest = max(widest, width if self._before_first_pair(index) else indent + width)
        return QSize(widest, self.heightForWidth(widest))

    def one_row_width(self) -> int:
        """Every item on one row: what the fold strip's items take."""
        return sum(item.sizeHint().width() for item in self._items) + sum(
            self._gap_before(index) for index in range(1, len(self._items))
        )

    def _first_pair(self) -> int:
        if self.PAIR in self._kinds:
            return self._kinds.index(self.PAIR)
        return len(self._kinds)

    def _before_first_pair(self, index: int) -> bool:
        return index < self._first_pair()

    def _indent(self) -> int:
        first = self._first_pair()
        if first >= len(self._items):
            return 0
        return sum(
            self._items[i].sizeHint().width() + self._gap_before(i + 1) for i in range(first)
        )

    def _gap_before(self, index: int) -> int:
        if self._kinds[index] == self.PAIR and self._kinds[index - 1] == self.PAIR:
            return OPTION_GAP
        return self._gap

    def _rows(self, width: int) -> list[tuple[int, list[tuple[int, int, int]]]]:
        """`(row height, [(item index, x, width)])` per row, x from the
        layout's left edge."""
        indent = self._indent()
        rows: list[tuple[int, list]] = []
        placed: list = []
        height = 0
        x = 0
        for index, item in enumerate(self._items):
            hint = item.sizeHint()
            item_width = hint.width()
            needed = item_width
            if self._kinds[index] == self.SEPARATOR and index + 1 < len(self._items):
                needed += self._gap + self._items[index + 1].sizeHint().width()
            if placed:
                gap = self._gap_before(index)
                if x + gap + needed > width:
                    rows.append((height, placed))
                    placed, height, x = [], 0, indent
                else:
                    x += gap
            if not placed and rows and self._kinds[index] == self.SEPARATOR:
                continue
            placed.append((index, x, item_width))
            x += item_width
            height = max(height, hint.height())
        if placed or not rows:
            rows.append((height, placed))
        return rows


class _WrapBox(QWidget):
    """The wrap-mode strip's one toolbar item, holding every other item.

    Expanding, so the toolbar gives it the row's full width, and the flow
    turns that width into a row count. **Its hint width is the one-row
    width**, not the widest item: Qt's toolbar row stretches only the last
    toolbar on a row, so a toolbar sharing this one's row would otherwise
    squeeze it to a tall column.

    **Reading `self.width()` for the hint height is safe here** although it
    is the "layout reads back its own output" shape: docked horizontally the
    width comes from the toolbar row and the height never feeds back into it.
    Floating, the width would come from this hint, which is why a floating
    strip folds instead. `resizeEvent` asks for a new layout pass only when
    the height it was given is not the one its width needs.
    """

    def __init__(self, spacing: int) -> None:
        super().__init__()
        self.flow = _OptionFlowLayout(spacing)
        self.setLayout(self.flow)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)

    def _height_at(self, width: int) -> int:
        if not self.testAttribute(Qt.WA_Resized):
            # Never laid out, so `width` is Qt's placeholder 640, not a row's.
            width = self.flow.one_row_width()
        return self.flow.heightForWidth(max(width, self.flow.minimumSize().width()))

    def sizeHint(self) -> QSize:
        return QSize(self.flow.one_row_width(), self._height_at(self.width()))

    def minimumSizeHint(self) -> QSize:
        return QSize(self.flow.minimumSize().width(), self._height_at(self.width()))

    def resizeEvent(self, event) -> None:
        # Against the size actually given, not a cached height: item sizes
        # can change (a font or DPI change) without the width changing.
        if self._height_at(event.size().width()) != event.size().height():
            self.updateGeometry()
        super().resizeEvent(event)


class ToolOptionsStrip(QToolBar):
    """The active tool's options, rendered from its schema."""

    #: An option field wrote through to the tool. Distinct from a colour
    #: change, but the window treats both as the same event for a live tool:
    #: see `MainWindow._tool_options_changed`.
    option_changed = pyqtSignal()

    #: The Finish button was clicked. The window, not this strip, decides
    #: what that means (`canvas.commit_tool`): this strip has no canvas.
    finish_requested = pyqtSignal()

    #: A field's edit is over: a tick toggled, a combo choice picked, a colour
    #: chosen, a spin box's typing finished. Not each keystroke into a spin
    #: box, which still needs the focus. The window hands focus back to a
    #: canvas being typed into on this, so the next letter types rather than
    #: picking a tool. Carries the field, since a spin box finishes on focus-out
    #: too, after the click that took the focus elsewhere.
    field_settled = pyqtSignal(QObject)

    def __init__(
        self, parent=None, wrap: bool = False, action_for=None, bind_key_tip=None
    ) -> None:
        super().__init__("Tool Options", parent)
        self.setObjectName(OPTIONS_STRIP_OBJECT_NAME)
        self.setMovable(True)
        self._wrap = bool(wrap)
        #: `command id -> QAction or None`, the window's own table. Asked at
        #: each rebuild, so the strip may be built before the menus are.
        self._action_for = action_for
        #: `(button, command id)`, so a command button's tooltip names its key.
        self._bind_key_tip = bind_key_tip
        #: Command id to its button, for tests and the rebuild path.
        self.command_buttons: dict[str, QToolButton] = {}
        #: Whether the current build is wrap mode, so a dock move rebuilds
        #: only when it changes which mode applies.
        self._built_wrapping = False
        self._wrap_box: _WrapBox | None = None
        self._tool = None
        self._document = None
        #: Option name to its widget, for tests and for the rebuild path.
        self.fields: dict[str, OptionSpinBox | OptionComboBox | OptionSliderField] = {}
        #: Group name to its popup button, for tests and the rebuild path.
        self.group_buttons: dict[str, QToolButton] = {}
        #: Group name to the option its button's checked state shows.
        self._group_switches: dict[str, str] = {}
        self._finish_button: QPushButton | None = None
        self._finish_enabled = False
        self._finish_tip = ""
        self._elide_closed_text = _ElideClosedText(self)
        self._rebuild()
        self.orientationChanged.connect(self._rebuild_if_mode_changed)
        self.topLevelChanged.connect(self._rebuild_if_mode_changed)

    @property
    def wrap(self) -> bool:
        """Whether the strip wraps when docked horizontally (see the module
        docstring); it folds otherwise."""
        return self._wrap

    def set_wrap(self, enabled: bool) -> None:
        self._wrap = bool(enabled)
        self._rebuild_if_mode_changed()

    @property
    def wrapping(self) -> bool:
        """Whether the strip is built in wrap mode right now."""
        return self._built_wrapping

    def _should_wrap(self) -> bool:
        return self._wrap and self.orientation() == Qt.Horizontal and not self.isFloating()

    def _rebuild_if_mode_changed(self, *_args) -> None:
        if self._should_wrap() != self._built_wrapping:
            self._rebuild()

    @property
    def tool(self):
        return self._tool

    @property
    def document(self):
        return self._document

    def set_tool(self, tool) -> None:
        self._tool = tool
        self._rebuild()

    def set_document(self, document) -> None:
        """Which document is open, because an option can depend on its kind.

        **Not a rebuild.** Which *widgets* the strip holds is a function of the
        tool's schema, which no document changes; only how they appear does. So
        this restates the states and leaves the widgets alone, and there is
        still one place, `_apply_option_states`, that decides how any field
        looks.

        Tearing down and re-adding here was tried and is wrong twice over.
        `load_path` calls this on an already-visible window, and the re-added
        widgets have had no layout pass by the time anything renders: measured,
        the options strip painted **no ink at all** while Qt went on reporting
        its geometry, which is exactly the "the geometry is a fiction" case
        `tools/chrome_density.py`'s cross-check exists to catch. It is also
        needless work on a path that runs on every undo and every palette edit.
        """
        self._document = document
        self._apply_option_states()

    def refresh(self) -> None:
        """Re-read the values from the tool.

        For the case where something other than this strip changed them -
        restoring them from settings at startup is the one that exists today.

        Safe with no tool because `fields` is empty then, and stated rather
        than left incidental: the loop body is what reaches the tool.

        **Every field kind answers `show_value`**, so this stays one call. It
        used to be `setValue(int(...))`, which a combo has no method for and a
        choice value is not a number for, and this is the startup path that
        restores persisted options, so the crash would have arrived one
        session after the option was first used, not while it was being built.

        **It reads `option_state`, not `option`.** Showing the stored value
        here would undo what `_rebuild` decided: open an indexed document and
        the Brush's edge is greyed and reading Stipple, then anything calling
        this, and `_restore_tool_defaults` does at startup, would put Smooth
        back into a disabled combo while the paint path went on stippling. The
        widget would lie and nothing would raise.
        """
        self._apply_option_states()

    def _apply_option_states(self) -> None:
        """Restate every field's enablement, value and tip from the tool.

        The one place that answers "how should this control look right now",
        so a field cannot be enabled by one path and valued by another.

        Safe with no tool because `fields` is empty then, and safe on an
        unbuilt option because those never join `fields` at all.

        **Per-choice greying is restated here too, not only at build time**,
        through `set_disabled_choices`, which re-enables before it disables:
        the fields outlive a document switch, so one document's refusals would
        otherwise stay greyed on the next.
        """
        for name, field in self.fields.items():
            option = self._tool.find_option(name)
            state = self._tool.option_state(name, self._document)
            field.setEnabled(state.enabled)
            set_disabled = getattr(field, "set_disabled_choices", None)
            if set_disabled is not None:
                set_disabled(state.disabled_choices)
            field.show_value(state.value)
            tip = state.reason or (option.tip if option is not None else "")
            field.setStatusTip(tip)
            field.setToolTip(tip)
        for group, switch in self._group_switches.items():
            state = self._tool.option_state(switch, self._document)
            self.group_buttons[group].setChecked(bool(state.value))

    def _rebuild(self) -> None:
        """Rebuild every field from the tool's schema.

        **The Finish button is added last, on every branch below, rather
        than returned around.** `clear()` just above wipes every action this
        toolbar holds, so a button meant to survive a tool switch has to be
        re-added each time rather than protected from removal; recreating it
        here alongside everything else is the simplest way to keep "always
        present" true without a second code path.

        **The bookkeeping is reset before `clear()`, not after.** `clear()`
        hides a focused spin box, which commits its typed text through
        `set_option`, and the window answers that with `refresh()`. A rebuild
        of the *same* tool (a mode switch, a dock move) would otherwise have
        `refresh()` restate fields that are on their way out.

        In wrap mode every item goes into one `_WrapBox` instead of straight
        onto the toolbar; the items themselves are the same either way.
        """
        self.fields = {}
        self.group_buttons = {}
        self._group_switches = {}
        # `clear()` only unparents a widget item, so the window's key tips would
        # keep each rebuilt command button alive and recomposed forever.
        for button in self.command_buttons.values():
            button.parentWidget().deleteLater()
        self.command_buttons = {}
        self.clear()
        if self._wrap_box is not None:
            self._wrap_box.deleteLater()
            self._wrap_box = None

        spacing = self.style().pixelMetric(QStyle.PM_ToolBarItemSpacing, None, self)
        self._built_wrapping = self._should_wrap()
        if self._built_wrapping:
            self._wrap_box = _WrapBox(spacing)

        if self._tool is None:
            self._add_item(QLabel(NO_TOOL_TEXT))
        else:
            self._add_item(QLabel(self._tool.title))
            self._add_separator()

            schema = self._tool.options_schema()
            if not schema:
                self._add_item(QLabel(NO_OPTIONS_TEXT))
            else:
                for position, (option, popup) in enumerate(strip_items(schema)):
                    self._add_item(
                        self._pair_for(option, position, spacing, popup),
                        _OptionFlowLayout.PAIR,
                    )
                self._apply_option_states()
            self._add_command_buttons(spacing)

        self._add_finish_button()
        if self._wrap_box is not None:
            self.addWidget(self._wrap_box)

    def _add_command_buttons(self, spacing: int) -> None:
        """One button per `Tool.strip_commands` id, showing the window's own
        action: its short `iconText`, tips and enabled state follow the
        action, so the button cannot disagree with the menu row. An id the
        window has no action for (a strip built on its own) gets no button.

        Spaced as an option pair is (`_pair_for`), so it reads as one more
        control of the tool rather than as part of the field before it.
        """
        if self._action_for is None:
            return
        for command_id in self._tool.strip_commands:
            action = self._action_for(command_id)
            if action is None:
                continue
            button = QToolButton()
            button.setDefaultAction(action)
            if self._bind_key_tip is not None:
                self._bind_key_tip(button, command_id)
            holder = QWidget()
            holder.setObjectName(OPTION_COMMAND_OBJECT_NAME_PREFIX + command_id)
            layout = QHBoxLayout(holder)
            margin = OPTION_GAP - spacing if self._wrap_box is None else 0
            layout.setContentsMargins(margin, 0, 0, 0)
            layout.setSpacing(0)
            layout.addWidget(button)
            self.command_buttons[command_id] = button
            self._add_item(holder, _OptionFlowLayout.PAIR)

    def _add_item(self, widget: QWidget, kind: int = _OptionFlowLayout.PLAIN) -> None:
        if self._wrap_box is not None:
            self._wrap_box.flow.add(widget, kind)
        else:
            self.addWidget(widget)

    def _add_separator(self) -> None:
        if self._wrap_box is None:
            self.addSeparator()
            return
        extent = self.style().pixelMetric(QStyle.PM_ToolBarSeparatorExtent, None, self)
        self._wrap_box.flow.add(_StripSeparator(extent), _OptionFlowLayout.SEPARATOR)

    def _pair_for(self, option, position: int, spacing: int, popup=()) -> QWidget:
        """One option's label and field as a single toolbar item, so the
        overflow chevron folds the whole option rather than one half of it.
        A group's popup button rides in the same item, for the same reason.

        Margins and spacing are set explicitly, since a fresh layout's style
        defaults would widen and heighten the band. In fold mode the toolbar's
        item spacing already sits before each option, so a left margin makes
        up the rest of `OPTION_GAP`; in wrap mode the flow puts the whole gap
        between pairs, since a margin would indent a pair starting a row.
        """
        pair = QWidget()
        pair.setObjectName(OPTION_PAIR_OBJECT_NAME_PREFIX + option.name)
        layout = QHBoxLayout(pair)
        margin = OPTION_GAP - spacing if position and self._wrap_box is None else 0
        layout.setContentsMargins(margin, 0, 0, 0)
        layout.setSpacing(spacing)
        layout.addWidget(QLabel(option.label))
        layout.addWidget(self._field_for(option))
        if popup:
            layout.addWidget(self._group_button_for(option.group, popup))
        return pair

    def _group_button_for(self, group: str, popup) -> QToolButton:
        """The button that opens a group's popup, its fields built here."""
        button = _GroupButton()
        button.setObjectName(OPTION_GROUP_OBJECT_NAME_PREFIX + group)
        button.setPopupMode(QToolButton.InstantPopup)
        switch = popup[0] if isinstance(popup[0], BoolOption) else None
        button.setText(switch.label if switch is not None else "…")
        button.setCheckable(switch is not None)
        button.setToolTip(
            switch.tip
            if switch is not None
            else "More options: " + ", ".join(option.label for option in popup) + "."
        )

        menu = QMenu(button)
        panel = _GroupPanel()
        grid = QGridLayout(panel)
        for row, option in enumerate(popup):
            grid.addWidget(QLabel(option.label), row, 0)
            grid.addWidget(self._field_for(option), row, 1)
        action = QWidgetAction(menu)
        action.setDefaultWidget(panel)
        menu.addAction(action)
        button.setMenu(menu)
        self.group_buttons[group] = button
        if switch is not None:
            self._group_switches[group] = switch.name
        return button

    def _add_finish_button(self) -> None:
        self._add_separator()
        button = QPushButton(FINISH_BUTTON_TEXT)
        button.setObjectName(FINISH_BUTTON_OBJECT_NAME)
        button.setEnabled(self._finish_enabled)
        button.setToolTip(self._finish_tip)
        button.clicked.connect(self.finish_requested.emit)
        self._finish_button = button
        self._add_item(button)

    @property
    def finish_button(self) -> QPushButton | None:
        return self._finish_button

    def set_finish_enabled(self, enabled: bool) -> None:
        """Whether landing the active tool right now would do anything.

        Called from the same place `MainWindow` already refreshes
        `edit-commit`'s own enabled state, not from a signal fired only on a
        successful stroke: not every path that ends a live tool's life fires
        one, and a button driven off that alone can stay lit over content
        that has already been discarded.
        """
        self._finish_enabled = bool(enabled)
        if self._finish_button is not None:
            self._finish_button.setEnabled(self._finish_enabled)

    def set_finish_tip(self, text: str) -> None:
        """The Finish button's tooltip, kept across a per-tool rebuild the
        way its enabled state is. The window words it, since it names a key."""
        self._finish_tip = text
        if self._finish_button is not None:
            self._finish_button.setToolTip(text)

    def set_option(self, name: str, value) -> None:
        """Write one option to the tool, then emit `option_changed`.

        The one path an active-tool edit takes, whether from a field or a
        command such as the tool size keys, so both reach the same refresh,
        footprint and live-preview seam. Unconditional: a caller that wants a
        no-op skipped decides that itself, since not every option's value is
        a scalar to compare. Field widgets are views, so this never sets one:
        the window answers `option_changed` with `refresh`, which restates
        them from the tool.
        """
        self._tool.set_option(name, value)
        self.option_changed.emit()

    def _field_for(self, option):
        """The widget for one option, from the shared builder.

        `field_for_option` handles the unbuilt case (disabled, never
        connected, both tips carrying the reason) and the built one (wired
        to write straight through to the tool). What is left here is `fields`
        bookkeeping, which is this strip's own: a built option joins it even
        if the open document makes it unavailable right now, since that is a
        per-document fact rather than a schema one, and `refresh` has to be
        able to find the widget in order to restate it.

        **`option_changed` fires after every active-tool write**, alongside the write
        itself rather than instead of it: a live tool's preview and a colour
        change reach the same seam in `MainWindow`, so an option-strip edit
        must raise the identical signal a colour change does.

        Clearing the old fields can commit pending text after the tool changed.
        That edit belongs to the outgoing tool, without notifying the active one.
        """

        def on_change(value, name=option.name, tool=self._tool) -> None:
            if tool is not self._tool:
                tool.set_option(name, value)
                return
            self.set_option(name, value)

        field = field_for_option(
            option,
            self._tool.option(option.name),
            on_change,
            allow_slider=True,
        )
        if isinstance(field, OptionSliderField):
            field.slider.setFixedWidth(STRIP_SLIDER_WIDTH)
            field.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        elif isinstance(field, OptionComboBox):
            field.setMaximumWidth(STRIP_COMBO_MAX_WIDTH)
            field.installEventFilter(self._elide_closed_text)
        if option.is_built:
            self.fields[option.name] = field
            self._announce_settling(field)
        return field

    def _announce_settling(self, field) -> None:
        """Wire `field_settled` to whichever signal ends an edit on `field`.

        To a `pyqtSlot`, never a lambda: a spin box can report
        `editingFinished` while the fields are being destroyed, and Qt drops
        a decorated slot's connection with its receiver, where a lambda
        reaches a deleted strip. Measured: with lambdas here the suite aborted
        in a teardown's deferred deletes. (`QSignalMapper.map` connected from
        PyQt5 sees no sender and maps nothing, also measured.)
        """
        if isinstance(field, QComboBox):
            field.activated.connect(self._field_settled)
        elif isinstance(field, QCheckBox):
            field.toggled.connect(self._field_settled)
        elif hasattr(field, "colour_changed"):
            field.colour_changed.connect(self._field_settled)
        elif hasattr(field, "editingFinished"):
            field.editingFinished.connect(self._field_settled)

    @pyqtSlot()
    def _field_settled(self) -> None:
        self.field_settled.emit(self.sender())
