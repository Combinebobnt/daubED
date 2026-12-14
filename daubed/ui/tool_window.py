"""A modeless dialog that lives as a tool window of the main window.

**Why a tool window rather than a plain dialog.** A parented `QDialog` is its
own top-level window, and a window shortcut only fires in the window it
belongs to, so while a plain dialog held focus no tool letter, Ctrl+Z or menu
key reached the main window at all. Clicking anything in the dialog gives it
focus, so that happened constantly. With `Qt.Tool` the dialog counts as part
of the main window for shortcut matching, and the window's keys keep working.

**What that costs, and what this class claims back.** Two kinds of key would
now reach the window that belong to the dialog:

- Return, keypad Enter and Delete (`DIALOG_KEYS`). The window binds Return and
  Enter to Commit and Deselect, which would take Return from a focused button,
  and Delete to Erase Selection, a document edit that must not come from a key
  aimed at a dialog control.
- Alt+letter mnemonics. The menu bar's mnemonics match here too, and Qt
  resolves a clash for the menu: Alt+A opened Adjustments rather than clicking
  an Apply button. So the dialog claims the override for a mnemonic one of its
  own live controls carries; Alt+letters it does not use still open menus.
"""

from __future__ import annotations

from PyQt5.QtCore import QEvent, Qt
from PyQt5.QtGui import QKeySequence
from PyQt5.QtWidgets import QAbstractButton, QApplication, QDialog, QLabel, QWidget

#: Unmodified keys a tool window keeps from the main window's shortcuts.
DIALOG_KEYS = (Qt.Key_Return, Qt.Key_Enter, Qt.Key_Delete)


def mnemonic_target(root: QWidget, sequence: QKeySequence) -> QWidget | None:
    """The live button or buddied label under `root` whose mnemonic is
    `sequence`, or None.

    Live means what Qt's own mnemonic dispatch requires: visible and enabled,
    and for a label, its buddy too.
    """
    for widget in root.findChildren((QAbstractButton, QLabel)):
        if isinstance(widget, QLabel):
            buddy = widget.buddy()
            live = buddy is not None and buddy.isVisible() and buddy.isEnabled()
        else:
            live = True
        if (
            live
            and widget.isVisible()
            and widget.isEnabled()
            and QKeySequence.mnemonic(widget.text()) == sequence
        ):
            return widget
    return None


def activate_mnemonic(target: QWidget) -> None:
    """Do what Qt does for an unambiguous mnemonic: click a button, focus a
    label's buddy (and click it, if the buddy is a button)."""
    if isinstance(target, QLabel):
        buddy = target.buddy()
        buddy.setFocus(Qt.ShortcutFocusReason)
        target = buddy
        if not isinstance(target, QAbstractButton):
            return
    if not target.isDown():
        target.animateClick()


class ToolWindowKeys:
    """Mixin for a `QDialog` subclass: the `Qt.Tool` flag plus the key claims.

    Kept apart from `ToolWindowDialog` so a dialog with its own base class
    (an operation's form, say) can become a tool window too. Call
    `_init_tool_window()` once the `QDialog` base is constructed.
    """

    def _init_tool_window(self) -> None:
        self.setWindowFlag(Qt.Tool)
        #: `(key, control)` of a claimed mnemonic whose key press is due.
        self._pending_mnemonic: tuple[int, QWidget] | None = None

    def event(self, event) -> bool:
        # A focused child's unclaimed override propagates up to here.
        if event.type() == QEvent.ShortcutOverride:
            if (
                event.modifiers() in (Qt.NoModifier, Qt.KeypadModifier)
                and event.key() in DIALOG_KEYS
            ):
                event.accept()
                return True
            if event.modifiers() == Qt.AltModifier and self._claim_mnemonic(event):
                return True
        return super().event(event)

    def _claim_mnemonic(self, event) -> bool:
        """Keep Alt+letter for this dialog's own mnemonics.

        A claimed override still delivers the key press to the focused
        control, where a spin box or combo would take the letter as typing,
        so the press is caught application-wide (focusing a buddy moves where
        it lands) and acted on there instead.
        """
        key = event.key()
        target = mnemonic_target(self, QKeySequence(int(Qt.AltModifier) | key))
        if target is None:
            return False
        event.accept()
        if self._pending_mnemonic is None:
            QApplication.instance().installEventFilter(self)
        self._pending_mnemonic = (key, target)
        return True

    def eventFilter(self, watched, event) -> bool:
        """Act on, and swallow, the key press a claimed mnemonic leads to."""
        if self._pending_mnemonic is None or event.type() != QEvent.KeyPress:
            return super().eventFilter(watched, event)
        key, target = self._pending_mnemonic
        self._pending_mnemonic = None
        QApplication.instance().removeEventFilter(self)
        if event.key() != key or event.modifiers() != Qt.AltModifier:
            return super().eventFilter(watched, event)
        activate_mnemonic(target)
        return True


class ToolWindowDialog(ToolWindowKeys, QDialog):
    """A `QDialog` flagged `Qt.Tool`, keeping its own keys from the window's."""

    def __init__(self, window) -> None:
        super().__init__(window)
        self._init_tool_window()


__all__ = [
    "DIALOG_KEYS",
    "ToolWindowDialog",
    "ToolWindowKeys",
    "activate_mnemonic",
    "mnemonic_target",
]
