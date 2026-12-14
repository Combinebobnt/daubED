"""Keep Return and keypad Enter in a focused entry field.

The window's Commit and Deselect action is bound to Return, and an enabled
window shortcut wins over a focused widget that does not claim the key at
`ShortcutOverride`. A plain `QLineEdit` or `QSpinBox` does not, so with the
action enabled, Return in one ran the commit and never reached the field: a
typed hex colour or a layer rename was left unapplied, silently. The action is
enabled whenever a selection exists, a tool is live, or the last Fill or Wand
click can still be re-tuned, which is most of the time.

`OptionSpinBox` makes the same claim in its own `event`; this is the form for a
widget that is not a subclass of ours, such as an item view's editor. The key
press itself still reaches the widget, so it applies its value as usual.
"""

from __future__ import annotations

from PyQt5.QtCore import QEvent, QObject, Qt


class _ReturnClaim(QObject):
    def eventFilter(self, watched, event) -> bool:
        if (
            event.type() == QEvent.ShortcutOverride
            and event.modifiers() in (Qt.NoModifier, Qt.KeypadModifier)
            and event.key() in (Qt.Key_Return, Qt.Key_Enter)
        ):
            event.accept()
            return True
        return False


def claim_return(widget):
    """Make `widget` keep Return and keypad Enter from window shortcuts, and
    return it. The filter is parented to the widget, so it goes with it."""
    widget.installEventFilter(_ReturnClaim(widget))
    return widget


__all__ = ["claim_return"]
