"""Apply Translation's generated form, with a text box and live readouts.

**The text box** takes a DECORATE `Translation` value as pasted. Every edit
re-parses it against the image's palette under the chosen engine, so
switching the engine re-parses too: a `#` or `@` clause is an error under
Zandronum and fine under UZDoom. While the text does not parse, the error
names the clause at fault and OK is disabled.

**The landing count** says how many pixels over the layers and selection the
run covers would change transparency, and what the guard does with them.

**Light and Cycle.** The canvas draws every indexed preview through the
Palette Preview dock's remap, so with either mode on, the preview would be
remapped twice. The dialog turns both off while it is open and puts them
back on Cancel and on OK alike: the baked pixels carry the translation, not
the light, so the dock's view is worth having back. (Apply Colormap's OK
leaves Light off instead, since its pixels do carry the light.) As the
Effect Brush's settings window it holds both off until it closes, and a
window rebuilt for the same effect is handed the hold (`modes`) rather than
taking its own (`palette_preview_dock.ModesHeldOff`).
"""

from __future__ import annotations

from PyQt5.QtWidgets import QDialog, QPlainTextEdit

from daubed.core.options import TextOption
from daubed.core.translation import parse
from daubed.ops.apply_colormap import count_landings, landing_text
from daubed.ops.apply_translation import ENGINE, GUARD, guarded, translation_text
from daubed.ops.over_layers import layers_refusal
from daubed.ui.dialog_layout import grow_to_fit, plain_label
from daubed.ui.operation_dialog import OperationDialog, preview_checkbox
from daubed.ui.palette_preview_dock import ModesHeldOff

MODES_NOTE = "Palette Preview's Light and Cycle are off while this window is open."
PLACEHOLDER = '"112:127=96:111", "128:143=[255,0,0]:[64,0,0]"'
#: Lines of text the box is tall enough for before it scrolls.
BOX_LINES = 4


class TranslationBox(QPlainTextEdit):
    """The `translation` option's field: plain multi-line text, reported on
    every edit. `show_value` is the field contract and reports nothing."""

    def __init__(self, value: str, edited, parent=None) -> None:
        super().__init__(parent)
        # Tab moves on, as in every other field; a translation holds no tabs.
        self.setTabChangesFocus(True)
        self.setPlaceholderText(PLACEHOLDER)
        line = self.fontMetrics().lineSpacing()
        margins = self.contentsMargins()
        frame = 2 * self.frameWidth() + margins.top() + margins.bottom()
        self.setMinimumHeight(BOX_LINES * line + frame + 2 * int(self.document().documentMargin()))
        self.show_value(value)
        self.textChanged.connect(lambda: edited(self.toPlainText()))

    def show_value(self, value) -> None:
        if value == self.toPlainText():
            return
        blocked = self.blockSignals(True)
        self.setPlainText(value)
        self.blockSignals(blocked)


class ApplyTranslationDialog(OperationDialog):
    def __init__(
        self, operation, document=None, parent=None, *, preview=None, layers=None,
        light=None, cycle=None, dock=None, modes=None,
    ) -> None:
        self._ready = False
        self._landings: dict = {}
        layers = None if layers is None else tuple(layers)
        super().__init__(operation, document, parent, preview=preview, layers=layers)

        layout = self.layout()
        self.error = plain_label(self)
        self.error.setAccessibleName("Translation error")
        self.landings = plain_label(self)
        self.modes_note = plain_label(self, MODES_NOTE)
        for label in (self.error, self.landings, self.modes_note):
            layout.insertWidget(layout.count() - 1, label)

        self._modes = modes if modes is not None else ModesHeldOff((light, cycle), dock=dock)
        self.modes_note.setVisible(self._modes.holding)
        self._ready = True
        self._settle()

    def _make_preview_box(self):
        if self._document is None:
            return None
        # Opened on an empty or broken translation, it still previews once fixed.
        return preview_checkbox(
            self._operation, self._values, self._document, self._push_preview, always=True,
        )

    def _make_field(self, option, state):
        if isinstance(option, TextOption):
            field = TranslationBox(
                state.value, lambda text: self._set_value(option.name, text), self,
            )
            field.setAccessibleName(option.label)
            return field
        return super()._make_field(option, state)

    # Refresh

    def _settle(self) -> None:
        super()._settle()
        if self._ready:
            self._refresh_readouts()

    def _refresh_readouts(self) -> None:
        reason = self._run_refusal()
        self.error.setText(reason)
        self.error.setVisible(bool(reason))
        self._set_ok_enabled(not reason)
        count = "" if reason else self._landing_count_text()
        self.landings.setText(count)
        self.landings.setVisible(bool(count))
        grow_to_fit(self)

    def _landing_count_text(self) -> str:
        if self._document is None:
            return ""
        try:
            table = guarded(self._document, self._values)
        except (ValueError, TypeError, OverflowError):
            return ""
        # Counted once per table: a modal dialog's image cannot move, and the
        # Effect Brush's window starts afresh when it has (`_renew_counts`).
        count = self._landings.get(table.landed)
        if count is None:
            count = self._landings[table.landed] = count_landings(
                self._document, table, self._layers,
            )
        return landing_text(count, GUARD.clamp(self._values["onto_transparent"]), done=False)

    def _run_refusal(self) -> str:
        """Why OK would refuse: the parse error first, naming its clause."""
        if self._document is None:
            # No palette to check indices against: the text's own faults only.
            try:
                parse(translation_text(self._values), ENGINE.clamp(self._values["engine"]))
            except ValueError as exc:
                return str(exc)
            return ""
        if self._layers:
            return layers_refusal(self._operation, self._document, self._layers, self._values)
        verdict = self._operation.can_run(self._document, self._values)
        return "" if verdict.enabled else verdict.reason

    def accept(self) -> None:
        if self._run_refusal():
            return
        super().accept()

    def done(self, result: int) -> None:
        self._modes.release(result == QDialog.Accepted)
        super().done(result)

    # ------------------------------------------------------------------
    # The Effect Brush's settings window (`ui/brush_host.py`)
    # ------------------------------------------------------------------

    def _draft_refusal(self) -> str:
        """Shown in this dialog's own label."""
        return self._run_refusal()

    def _renew_counts(self) -> None:
        """Count landings again after the image moved."""
        super()._renew_counts()
        self._landings.clear()
        self._refresh_readouts()


__all__ = ["MODES_NOTE", "PLACEHOLDER", "ApplyTranslationDialog", "TranslationBox"]
