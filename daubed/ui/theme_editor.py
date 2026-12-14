"""The theme editor: make or change a theme with colour pickers, no text editor.

It edits exactly what a theme file holds, the 13 window colours and the canvas
colours in `theme_store`, and hands back a `ThemeFile` for the caller to keep.
Saving, name collisions and switching to the result belong to the Settings
dialog, which already does all three for Import Theme.

**A preview pane, not a live application palette.** Switching the whole
program's palette on every pick would mean restoring it on Cancel, and the
application palette is session-wide state. The pane gets the edited palette
through its own `setPalette()`, which is also the route that reliably reaches
a parented widget: an application-level palette change does not, under every
platform plugin. So nothing outside this dialog changes until Save, and
Cancel has nothing to undo.

**Alphas are dropped.** A theme colour is `#rrggbb`; the pixel grid's and the
outline's alphas are program constants, applied by `themes.canvas_from`, so
the preview shows them as the canvas will.
"""

from __future__ import annotations

from functools import partial
from pathlib import Path

from PyQt5.QtCore import QRect, QSize, Qt
from PyQt5.QtGui import QColor, QPainter, QPalette
from PyQt5.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from daubed import theme_store
from daubed.ui import themes
from daubed.ui.colour_dialog import ask_colour

#: What each window colour is called in the editor, in plain words.
COLOUR_LABELS = {
    "window": "Window background",
    "window_text": "Window text",
    "base": "List and field background",
    "alternate_base": "Alternate list rows",
    "text": "List and field text",
    "button": "Button",
    "button_text": "Button text",
    "highlight": "Selected text background",
    "highlighted_text": "Selected text",
    "tooltip_base": "Tooltip background",
    "tooltip_text": "Tooltip text",
    "link": "Link",
    "link_visited": "Visited link",
}

#: The same for the colours around the image.
CANVAS_LABELS = {
    "backdrop": "Backdrop",
    "checker_light": "Checkerboard light",
    "checker_dark": "Checkerboard dark",
    "pixel_grid": "Pixel grid",
    "extent_outline": "Image outline",
}

#: The heading over the contrast notes, as the import summary words it.
CONTRAST_HEADING = "Text may be hard to read, under 3:1 contrast:"

#: Shown on a hex field.
HEX_TIP = "A colour as #rrggbb, or the six digits alone."

#: Save's hover text while greyed, one per reason; a name is checked first.
SAVE_NEEDS_NAME = "Give the theme a name to save it."
SAVE_NEEDS_HEX = "A colour field marked red is not #rrggbb or six digits: fix it to save."

#: How a hex field that cannot be read is marked.
INVALID_HEX_STYLE = "QLineEdit { border: 1px solid #d01010; }"

#: The dialog's default size, in pixels. The colour list scrolls, so this is
#: what keeps it from opening as tall as nineteen rows.
DEFAULT_SIZE = (760, 560)

#: The checker square in the canvas preview, in pixels.
CHECKER_CELL = 8


def paint_swatch_button(button: QPushButton, rgba) -> None:
    """Fill `button`'s face with `rgba`, its text black or white to read on it.

    Scoped to `QPushButton` so the fill cannot cascade into a child widget.
    A stylesheet background ignores the disabled palette, so a button painted
    this way looks the same greyed: keep it for buttons that are never
    disabled.
    """
    red, green, blue, alpha = rgba
    readable = "#000000" if QColor(red, green, blue).lightnessF() > 0.5 else "#ffffff"
    button.setStyleSheet(
        f"QPushButton {{ background-color: rgba({red}, {green}, {blue}, "
        f"{alpha / 255:.3f}); color: {readable}; }}"
    )


def _normalised_hex(text: str) -> str | None:
    """`text` as a theme colour, lowercased, or None. Takes `#rrggbb` or
    `rrggbb`."""
    value = text.strip()
    if not value.startswith("#"):
        value = f"#{value}"
    return value.lower() if theme_store.is_hex_colour(value) else None


class CanvasPreview(QWidget):
    """A strip of canvas furniture: the backdrop, a checkerboard patch with
    the pixel grid over it, and the image outline around the patch."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._canvas = themes.LIGHT_CANVAS
        self.setMinimumHeight(72)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    def sizeHint(self) -> QSize:
        return QSize(200, 72)

    def set_canvas(self, canvas: themes.CanvasColours) -> None:
        self._canvas = canvas
        self.update()

    def paintEvent(self, _event) -> None:
        canvas = self._canvas
        painter = QPainter(self)
        try:
            painter.fillRect(self.rect(), canvas.backdrop)
            patch = self._patch_rect()
            for row in range(patch.height() // CHECKER_CELL):
                for column in range(patch.width() // CHECKER_CELL):
                    colour = (
                        canvas.checker_light
                        if (row + column) % 2 == 0
                        else canvas.checker_dark
                    )
                    painter.fillRect(
                        patch.x() + column * CHECKER_CELL,
                        patch.y() + row * CHECKER_CELL,
                        CHECKER_CELL,
                        CHECKER_CELL,
                        colour,
                    )
            painter.setPen(canvas.pixel_grid)
            for x in range(patch.left() + CHECKER_CELL, patch.right(), CHECKER_CELL):
                painter.drawLine(x, patch.top(), x, patch.bottom())
            for y in range(patch.top() + CHECKER_CELL, patch.bottom(), CHECKER_CELL):
                painter.drawLine(patch.left(), y, patch.right(), y)
            painter.setPen(canvas.extent_outline)
            painter.setBrush(Qt.NoBrush)
            painter.drawRect(patch.adjusted(-1, -1, 0, 0))
        finally:
            painter.end()

    def _patch_rect(self) -> QRect:
        """The checker patch: a whole number of cells, centred, with backdrop
        all round it."""
        margin = 2 * CHECKER_CELL
        columns = max(1, (self.width() - 2 * margin) // CHECKER_CELL)
        rows = max(1, (self.height() - 2 * margin) // CHECKER_CELL)
        width = columns * CHECKER_CELL
        height = rows * CHECKER_CELL
        return QRect((self.width() - width) // 2, (self.height() - height) // 2, width, height)


class ThemeEditorDialog(QDialog):
    """Edit a theme's name and colours, with a preview. `result_file()` is the
    theme as edited; nothing is written here."""

    def __init__(
        self,
        name: str,
        colours: dict[str, str],
        canvas: dict[str, str],
        parent=None,
        *,
        title: str = "Theme editor",
        swatches=None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        self._swatches = swatches
        self._values = {key: colours[key].lower() for key in theme_store.COLOUR_KEYS}
        self._canvas_values = {key: canvas[key].lower() for key in theme_store.CANVAS_KEYS}
        self.colour_buttons: dict[str, QPushButton] = {}
        self.hex_fields: dict[str, QLineEdit] = {}

        self.name_edit = QLineEdit()
        self.name_edit.setMaxLength(theme_store.MAX_NAME_LENGTH)
        self.name_edit.setText(name)

        body = QHBoxLayout()
        body.addWidget(self._build_colour_list(), 1)
        body.addLayout(self._build_preview_column(), 1)

        self.buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        self.save_button = self.buttons.button(QDialogButtonBox.Save)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)

        name_row = QHBoxLayout()
        name_row.addWidget(QLabel("Name:"))
        name_row.addWidget(self.name_edit, 1)

        layout = QVBoxLayout(self)
        layout.addLayout(name_row)
        layout.addLayout(body, 1)
        layout.addWidget(self.buttons)

        self.name_edit.textChanged.connect(self._sync_save_button)
        for key in self._all_keys():
            self._show_value(key)
        self._refresh_preview()
        self._sync_save_button()
        self.resize(*DEFAULT_SIZE)

    # ------------------------------------------------------------------
    # Building
    # ------------------------------------------------------------------

    @staticmethod
    def _all_keys() -> tuple[str, ...]:
        return theme_store.COLOUR_KEYS + theme_store.CANVAS_KEYS

    def _build_colour_list(self) -> QScrollArea:
        holder = QWidget()
        column = QVBoxLayout(holder)
        column.addWidget(self._build_group("Window", COLOUR_LABELS))
        column.addWidget(self._build_group("Around the image", CANVAS_LABELS))
        column.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setWidget(holder)
        return scroll

    def _build_group(self, title: str, labels: dict[str, str]) -> QGroupBox:
        group = QGroupBox(title)
        grid = QGridLayout(group)
        for row, (key, label) in enumerate(labels.items()):
            button = QPushButton()
            button.setFixedWidth(48)
            button.setToolTip(f"Pick the {label.lower()} colour")
            button.clicked.connect(partial(self._pick, key))
            field = QLineEdit()
            field.setMaxLength(9)
            field.setToolTip(HEX_TIP)
            field.textEdited.connect(partial(self._on_hex_edited, key))
            field.editingFinished.connect(partial(self._on_hex_finished, key))
            # Without these both take the group's title, so every row reads alike.
            button.setAccessibleName(f"{label} colour")
            field.setAccessibleName(f"{label} hex")
            grid.addWidget(QLabel(label), row, 0)
            grid.addWidget(button, row, 1)
            grid.addWidget(field, row, 2)
            self.colour_buttons[key] = button
            self.hex_fields[key] = field
        grid.setColumnStretch(0, 1)
        return group

    def _build_preview_column(self) -> QVBoxLayout:
        column = QVBoxLayout()
        column.addWidget(QLabel("Preview:"))

        self.preview = QFrame()
        self.preview.setFrameShape(QFrame.StyledPanel)
        self.preview.setAutoFillBackground(True)
        inner = QVBoxLayout(self.preview)
        inner.addWidget(QLabel("Window text on the window background"))
        self.preview_field = QLineEdit("Text in a field")
        inner.addWidget(self.preview_field)
        buttons = QHBoxLayout()
        buttons.addWidget(QPushButton("Button"))
        greyed = QPushButton("Greyed button")
        greyed.setEnabled(False)
        buttons.addWidget(greyed)
        buttons.addStretch(1)
        inner.addLayout(buttons)
        self.preview_list = QListWidget()
        self.preview_list.setAlternatingRowColors(True)
        self.preview_list.addItems(["A list row", "The selected row", "Another row"])
        self.preview_list.setCurrentRow(1)
        self.preview_list.setFixedHeight(self.preview_list.sizeHintForRow(0) * 3 + 6)
        inner.addWidget(self.preview_list)
        self.preview_link = QLabel()
        self.preview_link.setTextInteractionFlags(Qt.NoTextInteraction)
        inner.addWidget(self.preview_link)

        # Tooltip roles drawn as an ordinary panel's: a real tooltip is its own
        # window and would not stay up.
        self.preview_tooltip = QFrame()
        self.preview_tooltip.setFrameShape(QFrame.Box)
        self.preview_tooltip.setAutoFillBackground(True)
        tip_layout = QVBoxLayout(self.preview_tooltip)
        tip_layout.setContentsMargins(4, 2, 4, 2)
        tip_layout.addWidget(QLabel("Tooltip text"))
        inner.addWidget(self.preview_tooltip, 0, Qt.AlignLeft)

        self.canvas_preview = CanvasPreview()
        inner.addWidget(self.canvas_preview)
        column.addWidget(self.preview)

        self.contrast_note = QLabel()
        self.contrast_note.setWordWrap(True)
        self.contrast_note.setTextFormat(Qt.PlainText)
        column.addWidget(self.contrast_note)
        column.addStretch(1)
        return column

    # ------------------------------------------------------------------
    # State
    # ------------------------------------------------------------------

    def value(self, key: str) -> str:
        """The colour `key` holds now, as `#rrggbb`."""
        if key in self._values:
            return self._values[key]
        return self._canvas_values[key]

    def colours(self) -> dict[str, str]:
        return dict(self._values)

    def canvas(self) -> dict[str, str]:
        return dict(self._canvas_values)

    def name(self) -> str:
        return self.name_edit.text().strip()

    def result_file(self) -> theme_store.ThemeFile:
        """The theme as edited. Stem and path are empty: whoever keeps it in
        the themes folder picks them."""
        return theme_store.ThemeFile(
            name=self.name(),
            stem="",
            path=Path(),
            colours=self.colours(),
            canvas=self.canvas(),
        )

    def set_value(self, key: str, colour: str) -> None:
        """Set `key` to `colour` (`#rrggbb`) and show it everywhere."""
        if key in self._values:
            self._values[key] = colour.lower()
        else:
            self._canvas_values[key] = colour.lower()
        self._show_value(key)
        self._mark_invalid(key, False)
        self._refresh_preview()

    def is_invalid(self, key: str) -> bool:
        """Whether `key`'s hex field holds text that is not a colour."""
        return bool(self.hex_fields[key].property("invalid"))

    # ------------------------------------------------------------------
    # Handlers
    # ------------------------------------------------------------------

    def keyPressEvent(self, event) -> None:
        # Enter in a field has already committed it; passed on, it would press
        # Save, the default button, and close the editor mid-edit.
        if event.key() in (Qt.Key_Return, Qt.Key_Enter) and isinstance(
            self.focusWidget(), QLineEdit
        ):
            event.accept()
            return
        super().keyPressEvent(event)

    def _pick(self, key: str) -> None:
        colour = QColor(self.value(key))
        label = {**COLOUR_LABELS, **CANVAS_LABELS}[key]
        chosen = ask_colour(
            self,
            (colour.red(), colour.green(), colour.blue(), 255),
            label,
            swatches=self._swatches,
        )
        if chosen is None:
            return
        red, green, blue, _alpha = chosen
        self.set_value(key, f"#{red:02x}{green:02x}{blue:02x}")

    def _on_hex_edited(self, key: str, text: str) -> None:
        colour = _normalised_hex(text)
        if colour is None:
            self._mark_invalid(key, True)
            return
        if key in self._values:
            self._values[key] = colour
        else:
            self._canvas_values[key] = colour
        paint_swatch_button(self.colour_buttons[key], (*QColor(colour).getRgb()[:3], 255))
        self._mark_invalid(key, False)
        self._refresh_preview()

    def _on_hex_finished(self, key: str) -> None:
        """Show a readable entry the way it is kept, `abcdef` as `#abcdef`.
        Only on leaving the field: rewriting it per keystroke moves the
        cursor. An unreadable one stays as typed, marked."""
        if not self.is_invalid(key):
            self.hex_fields[key].setText(self.value(key))

    def _show_value(self, key: str) -> None:
        colour = self.value(key)
        self.hex_fields[key].setText(colour)
        paint_swatch_button(self.colour_buttons[key], (*QColor(colour).getRgb()[:3], 255))

    def _mark_invalid(self, key: str, invalid: bool) -> None:
        field = self.hex_fields[key]
        if bool(field.property("invalid")) == invalid:
            return
        field.setProperty("invalid", invalid)
        field.setStyleSheet(INVALID_HEX_STYLE if invalid else "")
        self._sync_save_button()

    def _sync_save_button(self) -> None:
        """Save needs a name a theme file can keep, and every hex field
        readable: Save with one unreadable would keep its old colour unsaid."""
        name = self.name()
        named = bool(name) and name.isprintable()
        readable = not any(self.is_invalid(key) for key in self._all_keys())
        self.save_button.setEnabled(named and readable)
        self.save_button.setToolTip(
            "" if named and readable else SAVE_NEEDS_HEX if named else SAVE_NEEDS_NAME
        )

    def _live_theme(self) -> themes.Theme:
        return themes.Theme(
            name="",
            label=self.name(),
            canvas=themes.canvas_from(self._canvas_values, themes.LIGHT_CANVAS),
            palette=partial(themes.palette_from_colours, dict(self._values)),
        )

    def _refresh_preview(self) -> None:
        theme = self._live_theme()
        palette = theme.palette()
        _set_palette_throughout(self.preview, palette)
        tip = QPalette(palette)
        tip.setColor(QPalette.Window, palette.color(QPalette.ToolTipBase))
        tip.setColor(QPalette.WindowText, palette.color(QPalette.ToolTipText))
        _set_palette_throughout(self.preview_tooltip, tip)
        # Rich text takes its link colour from the application palette, not the
        # label's (measured: it stayed the app's), so the colours are inline.
        link = self.value("link")
        visited = self.value("link_visited")
        self.preview_link.setText(
            f'<a href="#" style="color:{link}">A link</a> and '
            f'<a href="#" style="color:{visited}">a visited one</a>'
        )
        self.canvas_preview.set_canvas(theme.canvas)
        notes = themes.low_contrast_notes(theme)
        self.contrast_note.setText("\n".join([CONTRAST_HEADING, *notes]))
        self.contrast_note.setVisible(bool(notes))


def _set_palette_throughout(widget: QWidget, palette: QPalette) -> None:
    # Under an application style sheet a parent's palette stops at its children
    # (measured: the field and list kept the app's Base), so set each one.
    widget.setPalette(palette)
    for child in widget.findChildren(QWidget):
        child.setPalette(palette)


def edit_theme(
    parent, title: str, name: str, colours: dict, canvas: dict, swatches=None
) -> theme_store.ThemeFile | None:
    """Run the editor, returning the theme as edited, or None on Cancel."""
    dialog = ThemeEditorDialog(
        name, colours, canvas, parent, title=title, swatches=swatches
    )
    try:
        if dialog.exec_() != QDialog.Accepted:
            return None
        return dialog.result_file()
    finally:
        dialog.deleteLater()


__all__ = [
    "CANVAS_LABELS",
    "COLOUR_LABELS",
    "CanvasPreview",
    "ThemeEditorDialog",
    "edit_theme",
    "paint_swatch_button",
]
