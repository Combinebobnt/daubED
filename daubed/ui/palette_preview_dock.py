"""The Palette Preview dock: Doom light and fog, and palette cycling, as views.

Both modes are **views, never edits**. Each is a 256-entry index-to-index
table applied when the canvas draws (`core/palette_view.py`): a COLORMAP row
is one, and a cycle phase is a permutation of a run of indices. The dock
computes the table and emits it through `display_remap_changed`; it never
reaches the canvas, never touches the document and never emits
`document_changed`. The window forwards the table to the canvas.

**Light** shows the image under one row of a light table, either computed
from the document's palette and a fade colour (a software renderer's fogged
or coloured sector) or read from a COLORMAP, FOGMAP or Boom colormap lump.
A table read from a WAD or pk3 whose own PLAYPAL differs from the image's
palette gets a warning: a row is applied to this image's indices directly,
and on a different palette those indices are other colours.

**Cycle** rotates a run of palette indices, playing or stepped. No
Doom-family engine cycles a palette, so this is an authoring aid for
designing an animated flat as a rotation, not a preview of the engine.

With both on, the cycle runs under the lit row (`compose(cycle, light)`).

**The cycle timer runs only while it has something to show**: Cycle on,
playing, an eligible (indexed, 256-colour) document, and the dock not
hidden. A tick recomputes the table and emits it; the canvas repaints
without recompositing.

**Hiding the dock turns both modes off**, so a lit or cycled canvas exists
only while its controls are there to say so. The decision follows the
dock's toggle action, not `visibilityChanged`, which also fires when the
dock is merely tabbed behind another. Checking either mode shows the dock.
"""

from __future__ import annotations

import weakref
from pathlib import Path
from typing import NamedTuple

import numpy as np
from PyQt5.QtCore import QPoint, QRect, QSize, Qt, QTimer, pyqtSignal
from PyQt5.QtGui import QColor, QIcon, QPixmap
from PyQt5.QtWidgets import (
    QAction,
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDockWidget,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLayout,
    QLayoutItem,
    QPushButton,
    QSlider,
    QSpinBox,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from daubed.core.layer import PixelKind
from daubed.core.palette_view import (
    COMPUTED_ROWS,
    compose,
    computed_light_table,
    cycle_remap,
)
from daubed.io.colormap_io import ColormapReadError, file_filter, read_colormaps
from daubed.io.colormap_io import row_labels as table_row_labels
from daubed.ui.return_claim import claim_return
from daubed.ui.scroll_areas import ContentSizedScrollArea
from daubed.ui.settings import (
    DEFAULT_CYCLE_SPEED,
    MAX_CYCLE_SPEED,
    MIN_CYCLE_SPEED,
    default_palette_preview,
)

#: Restored layouts are matched by object name, so this is not cosmetic.
PALETTE_PREVIEW_OBJECT_NAME = "PalettePreviewDock"

#: The light source list's first entry, always present.
COMPUTED_SOURCE_TEXT = "Computed from palette"

DEFAULT_FADE = (0, 0, 0)

LIGHT_ACTION_TIP = (
    "Show the image as a Doom-engine light level or fog draws it. Display "
    "only: no pixel changes."
)
CYCLE_ACTION_TIP = (
    "Rotate a run of palette colours on the canvas, to design an animated "
    "flat or texture. Display only: no pixel changes."
)

NOT_CONTIGUOUS = (
    "The marked swatches are not a run of consecutive palette indices. Sort "
    "the palette by index, then Shift-click a run."
)
TOO_FEW_MARKED = "Mark a run of at least two swatches to cycle."


def make_mode_actions(parent) -> tuple[QAction, QAction]:
    """The Light Preview and Palette Cycle toggles. The window builds them
    with its View menu, before the dock exists, and hands them to the dock,
    so the menu items and the dock's checkboxes are one state."""
    light = QAction("Light Previe&w", parent, checkable=True)
    light.setStatusTip(LIGHT_ACTION_TIP)
    cycle = QAction("Palette Cy&cle", parent, checkable=True)
    cycle.setStatusTip(CYCLE_ACTION_TIP)
    return light, cycle


class ModesHeldOff:
    """The dock's mode toggles a baking dialog turns off while it is open.

    The canvas draws every indexed preview through the dock's remap, so with
    Light or Cycle on, a baked preview would be remapped twice. Built with
    the toggles (None entries are skipped), which it switches off at once;
    `release` puts back each one that was on, unless the dialog's OK `bakes`.

    **A modeless holder** (the Effect Brush's settings window) lives beside
    the menu's own dialog, which leads to three rules:

    - Every holder not yet released is in `_live`. An accepted baking release
      forgets that the toggles it baked were on in every other live holder,
      so a window closed after the bake does not light the baked pixels again.
      Weakly held, so a holder whose dialog went away without reaching `done`
      does not stay listed for the life of the process.
    - `hand_over()` passes a hold to a replacement window, touching no toggle:
      a release and a fresh take would check Light again in between, and
      checking a mode shows and raises the dock.
    - `release` never unchecks a toggle (one turned on meanwhile stays on),
      and checks none when `dock` was showing at the take and is hidden now:
      the user hid it, and checking a mode would show it again.
    """

    #: Holders not yet released or handed over.
    _live: weakref.WeakSet = weakref.WeakSet()

    def __init__(self, actions, *, bakes: bool = False, dock=None) -> None:
        self._actions = tuple(action for action in actions if action is not None)
        self._was = [action.isChecked() for action in self._actions]
        self._bakes = bakes
        self._dock = dock
        self._dock_shown = dock is not None and not dock.isHidden()
        for action in self._actions:
            action.setChecked(False)
        if self._actions:
            ModesHeldOff._live.add(self)

    @property
    def holding(self) -> bool:
        return bool(self._actions)

    def hand_over(self) -> ModesHeldOff:
        """A holder taking over this hold as it is; this one then releases
        nothing."""
        heir = object.__new__(ModesHeldOff)
        heir._actions, heir._was = self._actions, self._was
        heir._bakes, heir._dock, heir._dock_shown = self._bakes, self._dock, self._dock_shown
        self._actions, self._was = (), []
        if self in ModesHeldOff._live:
            ModesHeldOff._live.discard(self)
            ModesHeldOff._live.add(heir)
        return heir

    def release(self, accepted: bool) -> None:
        """Once, from the dialog's `done`. An accepted baking run leaves the
        toggles off, since the pixels now carry what they showed."""
        actions, was = self._actions, self._was
        self._actions, self._was = (), []
        ModesHeldOff._live.discard(self)
        if not actions:
            return
        if accepted and self._bakes:
            for holder in list(ModesHeldOff._live):
                for index, action in enumerate(holder._actions):
                    if any(action is baked for baked in actions):
                        holder._was[index] = False
            return
        if self._dock_shown and self._dock.isHidden():
            return
        for action, on in zip(actions, was):
            if on:
                action.setChecked(True)


class LightState(NamedTuple):
    """The dock's Light controls, for a dialog that starts where they are."""

    #: The `ColormapSet` loaded with Load, or None.
    colormaps: object
    #: The file it was read from, or None.
    path: str | None
    #: The chosen table's index in `colormaps.tables`, or None for Computed.
    table: int | None
    row: int
    fade: tuple[int, int, int]


def playpal_mismatch(found, document) -> str:
    """A warning when colormap set `found` carries its own PLAYPAL and it is
    not `document`'s 256-colour palette, else ""."""
    if (
        found is not None
        and found.playpal is not None
        and document is not None
        and document.palette is not None
        and len(document.palette) == 256
        and not np.array_equal(found.playpal.entries[:, :3], document.palette.entries[:, :3])
    ):
        return (
            f"{found.source} has its own PLAYPAL, and it differs from this "
            "image's palette, so its rows may show the wrong colours here."
        )
    return ""


def ineligibility(document) -> str | None:
    """Why the modes are unavailable for `document`, or None when they are
    available: an indexed document with a 256-colour palette."""
    if document is None:
        return "Open an indexed image to preview its palette."
    if document.kind is not PixelKind.INDEX8 or document.palette is None:
        return "A truecolour image has no palette indices to preview."
    if len(document.palette) != 256:
        return (
            f"Needs a 256-colour palette; this image's has {len(document.palette)}."
        )
    return None


class _FlowLayout(QLayout):
    """Widgets left to right at their own size, wrapping onto a new line
    when the next one would pass the right edge.

    For the cycle's step and play buttons: side by side they need more than
    the dock's default width, so a fixed row either clips them or widens the
    whole dock. The minimum is the widest single button, and the height
    follows from the width the layout is given, never from its own geometry.
    """

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._items: list[QLayoutItem] = []
        self.setContentsMargins(0, 0, 0, 0)

    def addItem(self, item: QLayoutItem) -> None:
        self._items.append(item)

    def count(self) -> int:
        return len(self._items)

    def itemAt(self, index: int):
        return self._items[index] if 0 <= index < len(self._items) else None

    def takeAt(self, index: int):
        return self._items.pop(index) if 0 <= index < len(self._items) else None

    def expandingDirections(self):
        return Qt.Orientations(0)

    def hasHeightForWidth(self) -> bool:
        return True

    def heightForWidth(self, width: int) -> int:
        return self._arrange(QRect(0, 0, width, 0), place=False)

    def setGeometry(self, rect: QRect) -> None:
        super().setGeometry(rect)
        self._arrange(rect, place=True)

    def sizeHint(self) -> QSize:
        shown = [item.sizeHint() for item in self._items if not item.isEmpty()]
        width = sum(hint.width() for hint in shown) + self._gap() * max(0, len(shown) - 1)
        height = max((hint.height() for hint in shown), default=0)
        return QSize(width, height)

    def minimumSize(self) -> QSize:
        shown = [item.minimumSize() for item in self._items if not item.isEmpty()]
        return QSize(
            max((size.width() for size in shown), default=0),
            max((size.height() for size in shown), default=0),
        )

    def _gap(self) -> int:
        spacing = self.spacing()
        return spacing if spacing >= 0 else 6

    def _arrange(self, rect: QRect, *, place: bool) -> int:
        """Lay the items out in `rect`; return the height that took."""
        gap = self._gap()
        x, y, line_height = rect.x(), rect.y(), 0
        for item in self._items:
            if item.isEmpty():
                continue
            hint = item.sizeHint()
            if x > rect.x() and x + hint.width() > rect.x() + rect.width():
                x, y, line_height = rect.x(), y + line_height + gap, 0
            if place:
                item.setGeometry(QRect(QPoint(x, y), hint))
            x += hint.width() + gap
            line_height = max(line_height, hint.height())
        return y + line_height - rect.y()


class PalettePreviewDock(QDockWidget):
    """Light and cycle previews. Receives a document; never edits one."""

    #: The table the canvas should draw through, or None for none.
    display_remap_changed = pyqtSignal(object)
    #: Declared so the window wires every panel the same way. Never emitted.
    document_changed = pyqtSignal()
    #: A one-line refusal or note for the window's status bar.
    status_message = pyqtSignal(str)
    #: A remembered value changed; the window reads `preferences()`.
    preferences_changed = pyqtSignal()

    def __init__(self, parent=None, *, marked_indices=None, actions=None) -> None:
        super().__init__("Palette Preview", parent)
        self.setObjectName(PALETTE_PREVIEW_OBJECT_NAME)
        #: Returns the palette panel's marked indices. Injected so the dock
        #: never reaches into another panel.
        self._marked_indices = marked_indices
        self._document = None
        self._sources: list = []  # ColormapTable, in combo order after Computed
        self._source_set = None  # the ColormapSet they came from
        self._source_path: str | None = None
        self._fade = DEFAULT_FADE
        self._phase = 0
        self._playing = False
        self._emitted: bytes | None = None
        self._restoring = False

        self.light_action, self.cycle_action = (
            make_mode_actions(self) if actions is None else actions
        )
        for action in (self.light_action, self.cycle_action):
            action.toggled.connect(self._on_mode_toggled)

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)

        contents = QWidget()
        body = QVBoxLayout(contents)
        body.addWidget(self._build_light_group())
        body.addWidget(self._build_cycle_group())
        self.reason = QLabel()
        self.reason.setWordWrap(True)
        body.addWidget(self.reason)
        body.addStretch(1)
        # Scrolls rather than growing the column: tabbed with History, this
        # dock's minimum height would otherwise become the column's.
        scroll = ContentSizedScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setWidget(contents)
        self.setWidget(scroll)

        self.toggleViewAction().toggled.connect(self._on_toggle_view)
        self.set_document(None)

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    def _build_light_group(self) -> QGroupBox:
        group = QGroupBox("Light")
        column = QVBoxLayout(group)
        form = QFormLayout()
        column.addLayout(form)
        self.light_check = QCheckBox("Show lit")
        self._bind(self.light_check, self.light_action)
        form.addRow(self.light_check)

        self.source_combo = QComboBox()
        self.source_combo.addItem(COMPUTED_SOURCE_TEXT)
        self.source_combo.setToolTip(
            "Which light table to show: one computed from this image's palette, "
            "or one read with Load."
        )
        self.source_combo.currentIndexChanged.connect(self._on_source_changed)
        self.load_button = QPushButton("Load...")
        self.load_button.setToolTip(
            "Read COLORMAP, FOGMAP or Boom colormaps from a WAD, a pk3 or a raw lump."
        )
        self.load_button.clicked.connect(self._choose_source)
        # The dock opens about 220px wide inside, too narrow for a label, the
        # combo and Load side by side, so the combo takes a row of its own.
        source_row = QHBoxLayout()
        source_row.addWidget(QLabel("Source"))
        source_row.addStretch(1)
        source_row.addWidget(self.load_button)
        form.addRow(source_row)
        form.addRow(self.source_combo)

        self.row_slider = QSlider(Qt.Horizontal)
        self.row_slider.setRange(0, COMPUTED_ROWS - 1)
        self.row_slider.setToolTip("The light level to show: row 0 is full brightness.")
        self.row_slider.valueChanged.connect(self._on_row_changed)
        self.row_label = QLabel()
        form.addRow("Row", self.row_slider)
        form.addRow("", self.row_label)

        self.fade_button = QPushButton("Fade colour...")
        self.fade_button.setToolTip("The colour a computed table fades towards.")
        self.fade_button.clicked.connect(self._choose_fade)
        fade_row = QHBoxLayout()
        fade_row.addWidget(self.fade_button)
        fade_row.addStretch(1)
        form.addRow(fade_row)

        # Below the form rather than a row of it: a form gave this wrapped
        # label one line less than its wording needs at the dock's width.
        self.mismatch_label = QLabel()
        self.mismatch_label.setWordWrap(True)
        self.mismatch_label.hide()
        column.addWidget(self.mismatch_label)
        self._refresh_fade_button()
        return group

    def _build_cycle_group(self) -> QGroupBox:
        group = QGroupBox("Cycle")
        form = QFormLayout(group)
        self.cycle_check = QCheckBox("Cycle colours")
        self._bind(self.cycle_check, self.cycle_action)
        form.addRow(self.cycle_check)

        self.first_spin = claim_return(QSpinBox())
        self.last_spin = claim_return(QSpinBox())
        for spin in (self.first_spin, self.last_spin):
            spin.setRange(0, 255)
        self.last_spin.setValue(15)
        for spin in (self.first_spin, self.last_spin):
            spin.valueChanged.connect(self._on_range_changed)
        range_row = QHBoxLayout()
        range_row.addWidget(self.first_spin)
        range_row.addWidget(QLabel("to"))
        range_row.addWidget(self.last_spin)
        form.addRow("Indices", range_row)

        self.marked_button = QPushButton("Use marked swatches")
        self.marked_button.setToolTip(
            "Cycle the run of swatches marked in the palette (index order only)."
        )
        self.marked_button.clicked.connect(self.use_marked_swatches)
        form.addRow(self.marked_button)

        self.speed_spin = claim_return(QSpinBox())
        self.speed_spin.setRange(MIN_CYCLE_SPEED, MAX_CYCLE_SPEED)
        self.speed_spin.setValue(DEFAULT_CYCLE_SPEED)
        self.speed_spin.setSuffix(" steps/s")
        self.speed_spin.valueChanged.connect(self._on_speed_changed)
        form.addRow("Speed", self.speed_spin)

        self.play_button = QToolButton()
        self.play_button.setText("Play")
        self.play_button.setCheckable(True)
        self.play_button.setToolTip(
            "Rotate the run continuously at the set speed, while Cycle colours is ticked."
        )
        self.play_button.toggled.connect(self.set_playing)
        self.back_button = QToolButton()
        self.back_button.setText("Step back")
        self.back_button.clicked.connect(lambda: self.step(-1))
        self.forward_button = QToolButton()
        self.forward_button.setText("Step forward")
        self.forward_button.clicked.connect(lambda: self.step(+1))
        self.reverse_check = QCheckBox("Reverse")
        self.reverse_check.setToolTip("Rotate the run the other way.")
        self.reverse_check.toggled.connect(lambda _on: self._update_remap())
        buttons = _FlowLayout()
        for widget in (self.back_button, self.play_button, self.forward_button):
            buttons.addWidget(widget)
        form.addRow(buttons)
        form.addRow(self.reverse_check)
        self.phase_label = QLabel()
        form.addRow(self.phase_label)
        return group

    @staticmethod
    def _bind(check: QCheckBox, action: QAction) -> None:
        """One state for the menu item and the checkbox."""
        check.setStatusTip(action.statusTip())
        check.setToolTip(action.statusTip())
        check.toggled.connect(action.setChecked)
        action.toggled.connect(check.setChecked)
        action.changed.connect(lambda: check.setEnabled(action.isEnabled()))

    # ------------------------------------------------------------------
    # Document
    # ------------------------------------------------------------------

    @property
    def document(self):
        return self._document

    def set_document(self, document) -> None:
        """Called on every edit and switch, so it keeps the modes, range and
        phase, and only re-derives what the document decides."""
        self._document = document
        reason = ineligibility(document)
        eligible = reason is None
        for action, tip in (
            (self.light_action, LIGHT_ACTION_TIP),
            (self.cycle_action, CYCLE_ACTION_TIP),
        ):
            action.setEnabled(eligible)
            # The reason travels with the action, so Find Command and a menu hover show it.
            action.setStatusTip(reason if document is not None and reason else tip)
        for widget in (self.light_check, self.cycle_check):
            widget.setEnabled(eligible)
        self.reason.setText(reason or "")
        self.reason.setVisible(reason is not None)
        self._refresh_mismatch()
        self._refresh_phase_label()
        self._sync_timer()
        self._update_remap()

    @property
    def eligible(self) -> bool:
        return ineligibility(self._document) is None

    # ------------------------------------------------------------------
    # The table
    # ------------------------------------------------------------------

    @property
    def display_remap(self) -> np.ndarray | None:
        """The table the canvas should draw through now, or None."""
        if not self.eligible:
            return None
        parts = []
        if self.cycle_action.isChecked():
            parts.append(self.cycle_table())
        if self.light_action.isChecked():
            parts.append(self.light_table())
        if not parts:
            return None
        return compose(*parts)

    def light_table(self) -> np.ndarray:
        """The current light row as a remap. Eligible documents only."""
        table = self._current_rows()
        return table[min(self.row_slider.value(), len(table) - 1)]

    def cycle_table(self) -> np.ndarray:
        first, last = self.cycle_range
        direction = -1 if self.reverse_check.isChecked() else 1
        return cycle_remap(first, last, self._phase, direction)

    def _current_rows(self) -> np.ndarray:
        index = self.source_combo.currentIndex()
        if index <= 0 or index - 1 >= len(self._sources):
            return computed_light_table(self._document.palette, self._fade)
        return self._sources[index - 1].rows

    def _update_remap(self) -> None:
        """Emit the table if it differs from the last one emitted."""
        remap = self.display_remap
        key = None if remap is None else remap.tobytes()
        if key == self._emitted:
            return
        self._emitted = key
        self.display_remap_changed.emit(remap)

    def _on_mode_toggled(self, checked: bool) -> None:
        if checked and self.isHidden():
            self.show()
            self.raise_()
        self._sync_timer()
        self._update_remap()

    def _on_toggle_view(self, shown: bool) -> None:
        if not shown:
            self.light_action.setChecked(False)
            self.cycle_action.setChecked(False)
        self._sync_timer()

    def hideEvent(self, event) -> None:
        super().hideEvent(event)
        self._sync_timer()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._sync_timer()

    # ------------------------------------------------------------------
    # Light
    # ------------------------------------------------------------------

    def load_source(self, path) -> bool:
        """Read every table in `path` into the source list and pick the first.
        A file that cannot be read is reported in the dock and the status
        bar, never in a dialog, and leaves the list as it was."""
        try:
            found = read_colormaps(path)
        except (ColormapReadError, OSError) as error:
            self._show_mismatch(str(error))
            self.status_message.emit(str(error))
            return False
        self._source_set = found
        self._sources = list(found.tables)
        self._source_path = str(path)
        self.source_combo.blockSignals(True)
        self.source_combo.clear()
        self.source_combo.addItem(COMPUTED_SOURCE_TEXT)
        for label in found.labels:
            self.source_combo.addItem(label)
            self.source_combo.setItemData(
                self.source_combo.count() - 1, found.source, Qt.ToolTipRole
            )
        self.source_combo.setCurrentIndex(1)
        self.source_combo.blockSignals(False)
        self._on_source_changed(1)
        self._changed_preferences()
        return True

    def set_light_source(self, index: int) -> None:
        """0 for Computed, then the loaded tables in order."""
        self.source_combo.setCurrentIndex(index)

    def set_light_row(self, row: int) -> None:
        self.row_slider.setValue(row)

    @property
    def fade(self) -> tuple[int, int, int]:
        return self._fade

    def set_fade(self, rgb) -> None:
        fade = tuple(int(c) for c in rgb)
        if fade == self._fade:
            return
        self._fade = fade
        self._refresh_fade_button()
        self._update_remap()
        self._changed_preferences()

    def _choose_source(self) -> None:
        start = str(Path(self._source_path).parent) if self._source_path else ""
        path, _filter = QFileDialog.getOpenFileName(
            self, "Load Colormap", start, file_filter()
        )
        if path:
            self.load_source(path)

    def _choose_fade(self) -> None:
        colour = QColorDialog.getColor(QColor(*self._fade), self, "Fade Colour")
        if colour.isValid():
            self.set_fade((colour.red(), colour.green(), colour.blue()))

    def _on_source_changed(self, index: int) -> None:
        computed = index <= 0
        rows = COMPUTED_ROWS if computed else len(self._sources[index - 1].rows)
        self.row_slider.setMaximum(rows - 1)
        self.fade_button.setEnabled(computed)
        self._refresh_row_label()
        self._refresh_mismatch()
        self._update_remap()
        self._changed_preferences()

    def _on_row_changed(self, _row: int) -> None:
        self._refresh_row_label()
        self._update_remap()
        self._changed_preferences()

    def _refresh_row_label(self) -> None:
        index = self.source_combo.currentIndex()
        if index <= 0:
            labels = table_row_labels(COMPUTED_ROWS)
        else:
            labels = self._sources[index - 1].row_labels
        row = self.row_slider.value()
        self.row_label.setText(labels[row] if row < len(labels) else str(row))

    def _refresh_fade_button(self) -> None:
        swatch = QPixmap(16, 16)
        swatch.fill(QColor(*self._fade))
        self.fade_button.setIcon(QIcon(swatch))

    def _refresh_mismatch(self) -> None:
        """Warn when the chosen table's own PLAYPAL is not this palette."""
        text = ""
        if self.source_combo.currentIndex() > 0:
            text = playpal_mismatch(self._source_set, self._document)
        self._show_mismatch(text)

    def light_state(self) -> LightState:
        """The Light controls as they stand, whether or not Light is on."""
        index = self.source_combo.currentIndex()
        table = None if index <= 0 or index - 1 >= len(self._sources) else index - 1
        return LightState(
            self._source_set, self._source_path, table, self.row_slider.value(), self._fade,
        )

    def _show_mismatch(self, text: str) -> None:
        self.mismatch_label.setText(text)
        self.mismatch_label.setVisible(bool(text))

    # ------------------------------------------------------------------
    # Cycle
    # ------------------------------------------------------------------

    @property
    def cycle_range(self) -> tuple[int, int]:
        first, last = self.first_spin.value(), self.last_spin.value()
        return min(first, last), max(first, last)

    @property
    def phase(self) -> int:
        return self._phase

    @property
    def cycle_length(self) -> int:
        first, last = self.cycle_range
        return last - first + 1

    @property
    def playing(self) -> bool:
        return self._playing

    @property
    def cycle_running(self) -> bool:
        return self._timer.isActive()

    def set_cycle_range(self, first: int, last: int) -> None:
        self._restoring = True
        try:
            self.first_spin.setValue(first)
            self.last_spin.setValue(last)
        finally:
            self._restoring = False
        self._on_range_changed()

    def set_speed(self, steps_per_second: int) -> None:
        self.speed_spin.setValue(steps_per_second)

    def set_reverse(self, reverse: bool) -> None:
        self.reverse_check.setChecked(reverse)

    def set_playing(self, playing: bool) -> None:
        self._playing = bool(playing)
        if self.play_button.isChecked() != self._playing:
            self.play_button.setChecked(self._playing)
        self.play_button.setText("Pause" if self._playing else "Play")
        self._sync_timer()

    def step(self, delta: int) -> None:
        """Move the phase by `delta`, playing or paused."""
        self._phase = (self._phase + delta) % self.cycle_length
        self._refresh_phase_label()
        self._update_remap()

    def use_marked_swatches(self) -> bool:
        """Seed the range from the palette's marked run. Refused, with the
        reason in the status bar, unless the marks are consecutive indices:
        a Shift-click run is consecutive in display order, which is index
        order only while the palette is sorted by index."""
        marked = () if self._marked_indices is None else tuple(self._marked_indices())
        if len(marked) < 2:
            self.status_message.emit(TOO_FEW_MARKED)
            return False
        ordered = sorted(marked)
        if ordered != list(range(ordered[0], ordered[-1] + 1)):
            self.status_message.emit(NOT_CONTIGUOUS)
            return False
        self.set_cycle_range(ordered[0], ordered[-1])
        return True

    def _on_range_changed(self, _value=None) -> None:
        if self._restoring:
            return
        document = self._document
        top = 255 if document is None or document.palette is None else len(document.palette) - 1
        for spin in (self.first_spin, self.last_spin):
            if spin.value() > top:
                spin.setValue(top)
        self._phase = 0
        self._refresh_phase_label()
        self._update_remap()
        self._changed_preferences()

    def _on_speed_changed(self, _value: int) -> None:
        self._sync_timer()
        self._changed_preferences()

    def _refresh_phase_label(self) -> None:
        self.phase_label.setText(f"Phase {self._phase} / {self.cycle_length}")

    def _sync_timer(self) -> None:
        run = (
            self._playing
            and self.cycle_action.isChecked()
            and self.eligible
            and not self.isHidden()
        )
        self._timer.setInterval(round(1000 / self.speed_spin.value()))
        if run and not self._timer.isActive():
            self._timer.start()
        elif not run and self._timer.isActive():
            self._timer.stop()

    def _tick(self) -> None:
        self.step(+1)

    # ------------------------------------------------------------------
    # Preferences
    # ------------------------------------------------------------------

    def preferences(self) -> dict:
        index = self.source_combo.currentIndex()
        first, last = self.cycle_range
        return {
            "source": self._source_path,
            "table": None if index <= 0 else self.source_combo.itemText(index),
            "row": self.row_slider.value(),
            "fade": list(self._fade),
            "speed": self.speed_spin.value(),
            "first": first,
            "last": last,
        }

    def apply_preferences(self, preferences: dict) -> None:
        """Restore what `preferences()` returned, loading the source again.
        A source that no longer reads falls back to Computed quietly."""
        values = {**default_palette_preview(), **preferences}
        self._restoring = True
        try:
            source = values["source"]
            if source and Path(source).exists():
                self.load_source(source)
                table = values["table"]
                if table is not None:
                    index = self.source_combo.findText(table)
                    self.source_combo.setCurrentIndex(max(0, index))
                self._show_mismatch("")
                self._refresh_mismatch()
            self.set_fade(values["fade"])
            self.row_slider.setValue(int(values["row"]))
            self.speed_spin.setValue(int(values["speed"]))
            self.first_spin.setValue(int(values["first"]))
            self.last_spin.setValue(int(values["last"]))
        finally:
            self._restoring = False
        self._phase = 0
        self._refresh_phase_label()
        self._update_remap()

    def _changed_preferences(self) -> None:
        if not self._restoring:
            self.preferences_changed.emit()
