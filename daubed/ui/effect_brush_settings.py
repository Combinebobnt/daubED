"""The Effect Brush's settings window: an operation's form, modeless and live.

The Effect Brush paints with the values its effect's operation holds, so its
Settings button edits those values and applies nothing. Tuning is done
between strokes (change the radius, paint, change it again), which a modal
dialog turns into a round trip per try. So this is `OperationDialog`'s whole
form in a `Qt.Tool` window (`ui/tool_window.py`) that stays open while the
canvas is painted on, and the form cannot drift from the menu item's dialog.

**Values are stored on every edit**, not on close: the next stroke paints
what the form shows. Each edit is handed to the window's `store` callback,
which asks the operation's `can_run` and answers a reason when it refuses.
A refused draft is not stored (the brush keeps the last accepted values), its
reason shows under the form, and no preview is pushed for it, so a refused
draft is never shown as what a stroke would paint. What was stored is read
back from the operation, since `set_option` clamps.

**There is no OK or Cancel.** Revert puts back the values the window opened
on, which is the safety Cancel used to give; Restore Defaults and Close stay.
No button is a default, so Return in a spin box only commits its text.

**The preview is "what a full stroke would look like", shown while tuning and
gone while painting.** It is a whole-image overlay, so left up during a
stroke it would hide what the brush paints. `hide_preview` (called when a
stroke starts, whatever the window manager did with focus, and when playback
starts) clears it; it comes back only when the window is activated or edited,
and only while `may_preview` says nothing is moving underneath.

**Every close goes through `done`**, Escape, Close and the window's own
`shut` alike: going live off first means a focused spin box committing its
text as the window hides stores nothing, and the preview and any colour pick
are let go before the window is.

**Values moved elsewhere re-show on activate.** The menu item's own dialog, a
run or a macro may store other values on the same operation; they are
compared with what this window last stored, never with the form, so a refused
draft survives a click away and back. What a dialog counts from the image
once (the generated form's level counts and stops cache) is renewed on
activate, and before a showing preview is rebuilt, only when the active
layer, its revision or the selection has moved (`_renew_counts`), and the
snapshots it was built with are handed to it afresh (`take_inputs`).

**The live behaviour is a mixin, `LiveBrushSettings`**, so one window class
per dialog (`BRUSH_WINDOWS`) shares it. It reaches its dialog only through
`ui/brush_host.py`'s `BrushHost` contract. A window rebuilt for the same
effect (a layer switch, say) is handed the old one's `view_state()`, so the
tab that was showing stays showing; values are never carried, since they
were stored as they were made. A dialog holding Palette Preview's modes off
(`_modes`, Apply Colormap and Apply Translation) hands its hold to the
replacement too (`take_hold`), so the dock's toggles do not flicker on and
off across it.
"""

from __future__ import annotations

from PyQt5.QtCore import QEvent, Qt
from PyQt5.QtWidgets import QDialogButtonBox, QPushButton

from daubed.ui.apply_colormap_dialog import ApplyColormapDialog
from daubed.ui.apply_translation_dialog import ApplyTranslationDialog
from daubed.ui.channel_mixer_dialog import ChannelMixerDialog
from daubed.ui.dialog_help import plain_title
from daubed.ui.dialog_layout import grow_to_fit, plain_label
from daubed.ui.dither_dialog import DitherDialog
from daubed.ui.edge_detection_dialog import EdgeDetectionDialog
from daubed.ui.hue_saturation_dialog import HueSaturationDialog
from daubed.ui.levels_dialog import LevelsDialog
from daubed.ui.match_colours_dialog import MatchColoursDialog
from daubed.ui.modal_pick import ModalPickGrab
from daubed.ui.operation_dialog import OperationDialog, built_values
from daubed.ui.shift_to_target_dialog import ShiftToTargetDialog
from daubed.ui.threshold_dialog import ThresholdDialog
from daubed.ui.tool_window import ToolWindowKeys
from daubed.ui.white_balance_dialog import WhiteBalanceDialog

REVERT_TEXT = "Revert"
REVERT_TIP = "Put back the values this window opened on."


def _count_key(document) -> tuple | None:
    """What a level count depends on: the active layer, its revision (two
    layers can share one) and the selection. Objects, not ids, so a freed
    selection's address cannot pass for a new one (`_same_count`)."""
    if document is None:
        return None
    layer = document.active_layer
    return (layer, getattr(layer, "revision", None), document.selection)


def _same_count(one, other) -> bool:
    if one is None or other is None:
        return one is other
    return one[0] is other[0] and one[1] == other[1] and one[2] is other[2]


def _layout_holding(layout, widget):
    """`(layout, index)` of the layout item holding `widget`, searched
    through nested layouts, or None."""
    if layout is None:
        return None
    for index in range(layout.count()):
        item = layout.itemAt(index)
        if item.widget() is widget:
            return layout, index
        if (found := _layout_holding(item.layout(), widget)) is not None:
            return found
    return None


class LiveBrushSettings:
    """Mixin making an operation's dialog the brush's live settings window:
    `class W(LiveBrushSettings, ToolWindowKeys, SomeDialog)`, the dialog
    inheriting `BrushHost` (`ui/brush_host.py`), whose methods are all this
    reaches beyond the dialog's `_operation`, `_document`, `_values`,
    `_apply_preset`, `_restore_defaults` and `_push_preview`.

    `store(values) -> str` stores built values and answers why it refused, or
    "". `preview` shows a spec or clears with None; `current_preview()` says
    what is showing, so a clear never takes down another dialog's preview.
    `may_preview()` is false while a stroke is held or playback runs.
    `inputs()` answers the keywords the dialog would be built with now, for
    `take_inputs`. Every other keyword goes to the dialog untouched.
    """

    def __init__(
        self, operation, document, parent, *, store, preview, current_preview, may_preview,
        inputs=None, **dialog_arguments,
    ) -> None:
        # The base's __init__ settles once, reaching every override below.
        self._store = store
        self._show_preview = preview
        self._current_preview = current_preview
        self._may_preview = may_preview
        self._inputs = inputs
        self._live = False
        self._showing = False
        #: Set while an activate resyncs, which then pushes the preview once.
        self._resyncing = False
        #: Whether the window manager has this window active (its own events).
        self._active = False
        self._refused = ""
        self._pushed = None
        self._stored = built_values(operation, operation.options)
        self._counted = _count_key(document)
        self._brush_buttons = None
        super().__init__(
            operation, document, parent, preview=self._record_preview, **dialog_arguments,
        )
        self._init_tool_window()
        self.setWindowTitle(f"{plain_title(operation.title, operation.name)} (Effect Brush)")
        #: Shows only a refusal the store gave: a dialog shows its own.
        self._store_refusal_label = getattr(self, "values_refusal_label", None)
        if self._store_refusal_label is None:
            self._store_refusal_label = self._own_refusal_label()
        for button in self.findChildren(QPushButton):
            button.setAutoDefault(False)
            button.setDefault(False)
        self._live = True
        if self.stores_opening_draft:
            self._values_changed()
        #: Revert's target: the values the form opened on.
        self._opened_with = built_values(operation, self._values)

    def _own_refusal_label(self):
        """A hidden label above the button box, for a dialog without one."""
        label = plain_label(self)
        label.hide()
        found = _layout_holding(self.layout(), self._brush_buttons)
        if found is None:
            self.layout().addWidget(label)
        else:
            layout, index = found
            layout.insertWidget(index, label)
        return label

    def _make_buttons(self) -> QDialogButtonBox:
        buttons = QDialogButtonBox(QDialogButtonBox.RestoreDefaults | QDialogButtonBox.Close)
        self._ok_button = None
        self._brush_buttons = buttons
        self.revert_button = buttons.addButton(REVERT_TEXT, QDialogButtonBox.ResetRole)
        self.revert_button.setToolTip(REVERT_TIP)
        self.revert_button.clicked.connect(self.revert)
        buttons.button(QDialogButtonBox.RestoreDefaults).clicked.connect(self._restore_defaults)
        buttons.rejected.connect(self.reject)
        return buttons

    def _set_ok_enabled(self, enabled: bool) -> None:
        """There is no OK to grey."""

    def _values_changed(self) -> None:
        if not self._live:
            return
        values = built_values(self._operation, self._values)
        # A draft the dialog refuses shows why in the dialog's own label.
        reason = ""
        refused = self._draft_refusal()
        if not refused:
            moved = values != self._stored
            reason = self._store(values) if moved else ""
            if not reason:
                self._stored = built_values(self._operation, self._operation.options)
                if moved:
                    self._draft_stored()
        self._refused = refused or reason
        label = self._store_refusal_label
        if label.text() != reason or label.isVisibleTo(self) != bool(reason):
            label.setText(reason)
            label.setVisible(bool(reason))
            if reason:
                grow_to_fit(self)
        # An edit in the active window is someone tuning: show what they tune.
        # Not a spin box committing on focus-out after the window went inactive.
        if self._active:
            self._showing = True

    def _push_preview(self, *_signal_arguments) -> None:
        # A dialog may connect this to a signal that carries a value.
        if not self._live or self._resyncing:
            return
        if self._showing and not self._refused and self._may_preview():
            super()._push_preview()
        else:
            self._clear_preview()

    def _record_preview(self, spec) -> None:
        if spec is None:
            self._clear_preview()
            return
        self._pushed = spec
        self._show_preview(spec)

    def _clear_preview(self) -> None:
        pushed, self._pushed = self._pushed, None
        if pushed is not None and self._current_preview() is pushed:
            self._show_preview(None)

    def event(self, event) -> bool:
        kind = event.type()
        if kind in (QEvent.WindowActivate, QEvent.WindowDeactivate):
            self._active = kind == QEvent.WindowActivate
        if self._live and kind == QEvent.WindowActivate:
            self._resyncing = True
            try:
                self.resync()
            finally:
                self._resyncing = False
            self._showing = True
            self._push_preview()
        elif self._live and kind == QEvent.WindowDeactivate:
            self.hide_preview()
        return super().event(event)

    @property
    def is_showing_preview(self) -> bool:
        return self._showing

    def hide_preview(self) -> None:
        """Take the preview down until the window is activated or edited."""
        self._showing = False
        self._clear_preview()

    def stroke_started(self) -> None:
        self.hide_preview()

    def suspend_preview(self) -> None:
        """Take the preview down before the main window writes the image (an
        undo, a run), joining its build, but keep showing: the refresh that
        follows the write builds a fresh one."""
        self._clear_preview()

    def show_inactive(self, inactive: bool) -> None:
        """Show without taking activation when `inactive`: a bare `show()`
        of a tool window activates it, and focus would leave the canvas."""
        self.setAttribute(Qt.WA_ShowWithoutActivating, inactive)
        self.show()

    def refresh_preview(self) -> None:
        """Rebuild a showing preview against the image as it is now (an undo
        or a selection edit made from the main window)."""
        if self._live and self._showing:
            # The image moved under a showing preview: recount before building.
            self._resyncing = True
            try:
                self._recount()
            finally:
                self._resyncing = False
            self._push_preview()

    def _refresh_inputs(self) -> None:
        if self._inputs is not None:
            self.take_inputs(self._inputs())

    def _recount(self) -> None:
        key = _count_key(self._document)
        if not _same_count(key, self._counted):
            self._counted = key
            self._renew_counts()

    def resync(self) -> None:
        """Re-show values stored elsewhere since this window last stored,
        renew what was counted from the image if it moved under the count,
        and take fresh inputs."""
        self._recount()
        self._refresh_inputs()
        now = built_values(self._operation, self._operation.options)
        if now == self._stored:
            return
        moved = {name: value for name, value in now.items() if self._stored.get(name) != value}
        self._stored = now
        self._land_values(moved)

    def revert(self) -> None:
        self._land_values(dict(self._opened_with))

    def take_hold(self):
        """Give the dialog's hold on Palette Preview's modes (`_modes`) to the
        window replacing this one, which is built with `modes=`; this one's
        close then releases nothing. None where it holds none."""
        modes = getattr(self, "_modes", None)
        return None if modes is None else modes.hand_over()

    def shut(self) -> None:
        """Close for good, through `done` like every other close."""
        if self.isVisible():
            self.close()
        else:
            self.done(self.Rejected)

    def done(self, result: int) -> None:
        self._live = False
        self._showing = False
        self._clear_preview()
        for grab in self.findChildren(ModalPickGrab):
            grab.cancel()
        super().done(result)
        # Later, never now: the close may come from a shortcut inside this window.
        self.deleteLater()


class EffectBrushSettingsWindow(LiveBrushSettings, ToolWindowKeys, OperationDialog):
    """The generated form as the brush's settings window."""


class ApplyColormapBrushWindow(LiveBrushSettings, ToolWindowKeys, ApplyColormapDialog):
    """Apply Colormap as the brush's settings window."""


class ApplyTranslationBrushWindow(LiveBrushSettings, ToolWindowKeys, ApplyTranslationDialog):
    """Apply Translation as the brush's settings window."""


class LevelsBrushWindow(LiveBrushSettings, ToolWindowKeys, LevelsDialog):
    """Levels as the brush's settings window."""


class HueSaturationBrushWindow(LiveBrushSettings, ToolWindowKeys, HueSaturationDialog):
    """Hue / Saturation as the brush's settings window."""


class ChannelMixerBrushWindow(LiveBrushSettings, ToolWindowKeys, ChannelMixerDialog):
    """Channel Mixer as the brush's settings window."""


class MatchColoursBrushWindow(LiveBrushSettings, ToolWindowKeys, MatchColoursDialog):
    """Match Colours as the brush's settings window."""


class DitherBrushWindow(LiveBrushSettings, ToolWindowKeys, DitherDialog):
    """Dither as the brush's settings window."""


class EdgeDetectionBrushWindow(LiveBrushSettings, ToolWindowKeys, EdgeDetectionDialog):
    """Edge Detection as the brush's settings window."""


class WhiteBalanceBrushWindow(LiveBrushSettings, ToolWindowKeys, WhiteBalanceDialog):
    """White Balance as the brush's settings window."""


class ShiftToTargetBrushWindow(LiveBrushSettings, ToolWindowKeys, ShiftToTargetDialog):
    """Shift to Target as the brush's settings window."""


class ThresholdBrushWindow(LiveBrushSettings, ToolWindowKeys, ThresholdDialog):
    """Threshold as the brush's settings window."""


#: `{dialog key: window class}`, "" for the generated form. An effect whose
#: dialog key is missing here (an addon's) opens its dialog modally instead.
BRUSH_WINDOWS: dict[str, type] = {
    "": EffectBrushSettingsWindow,
    "apply_colormap": ApplyColormapBrushWindow,
    "apply_translation": ApplyTranslationBrushWindow,
    "channel_mixer": ChannelMixerBrushWindow,
    "dither": DitherBrushWindow,
    "edge_detection": EdgeDetectionBrushWindow,
    "hue_saturation": HueSaturationBrushWindow,
    "levels": LevelsBrushWindow,
    "match_colours": MatchColoursBrushWindow,
    "shift_to_target": ShiftToTargetBrushWindow,
    "threshold": ThresholdBrushWindow,
    "white_balance": WhiteBalanceBrushWindow,
}


__all__ = [
    "BRUSH_WINDOWS",
    "ApplyColormapBrushWindow",
    "ApplyTranslationBrushWindow",
    "ChannelMixerBrushWindow",
    "DitherBrushWindow",
    "EdgeDetectionBrushWindow",
    "EffectBrushSettingsWindow",
    "HueSaturationBrushWindow",
    "LevelsBrushWindow",
    "LiveBrushSettings",
    "MatchColoursBrushWindow",
    "REVERT_TEXT",
    "ShiftToTargetBrushWindow",
    "ThresholdBrushWindow",
    "WhiteBalanceBrushWindow",
]
