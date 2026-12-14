"""What the Effect Brush's settings window asks of the dialog it is built on.

`ui/effect_brush_settings.py`'s `LiveBrushSettings` turns an operation's
dialog into a modeless window that stores each edit. It reaches the dialog
only through the methods below, so a dialog that inherits this class meets
the contract by default and overrides only what its own assumptions need.

**The defaults live here, not on the mixin.** The mixin comes first in a
window's method order, so a default defined there would hide the dialog's
own version of the same method (a dialog's own `view_state`, say).

No Qt base class: `OperationDialog` and the hand-built dialogs each bring
their own `QDialog`, and this sits beside it.

The methods a host provides itself, with no default here:

- `_make_buttons()` returns the dialog's button box with Restore Defaults
  wired. A dialog adds any buttons of its own to the box once it comes
  back, never inside `_make_buttons`, since the window overrides it.
- `_operation`, `_document`, `_values`, `_apply_preset(values)`,
  `_restore_defaults()` and `_push_preview()`.

A dialog calls `_values_changed()` in its value tail, before its preview is
pushed; the default here does nothing, so the dialog opened modally is
unchanged.
"""

from __future__ import annotations


class BrushHost:
    """The contract defaults of a dialog the brush window can be built on."""

    #: Store the draft the dialog opens on, once, as the window goes live: for
    #: a dialog that replaces a remembered value at open, so the form never
    #: shows a value the brush does not paint.
    stores_opening_draft = False

    def _values_changed(self) -> None:
        """Called in the value tail, before the preview: the brush window
        stores the values here."""

    def _set_ok_enabled(self, enabled: bool) -> None:
        """Grey or enable OK. Must do nothing where there is no OK button."""

    def _draft_refusal(self) -> str:
        """Why the dialog itself refuses the current values, or "". Answered
        only by a dialog that shows that reason in a label of its own: the
        window then stores nothing and shows no second copy of it."""
        return ""

    def _land_values(self, values: dict) -> None:
        """Put `values` in as one edit (a resync or Revert)."""
        self._apply_preset(values)

    def _renew_counts(self) -> None:
        """Retake whatever was counted from the image once, at open."""

    def take_inputs(self, extra: dict) -> None:
        """Take fresh copies of the snapshots handed in at open (`extra`, the
        keywords the dialog was built with), updating only what reads them.
        Never runs the value tail."""

    def _refresh_inputs(self) -> None:
        """Ask for fresh inputs before a click that reads them; the brush
        window fetches them, a plain dialog has none to fetch."""

    def view_state(self):
        """What is showing (a tab, a channel), not a value; None for nothing."""
        return None

    def restore_view_state(self, state) -> None:
        """Show again what `view_state()` returned on a replaced window."""

    def _draft_stored(self) -> None:
        """Called once the window has stored the current values."""


__all__ = ["BrushHost"]
