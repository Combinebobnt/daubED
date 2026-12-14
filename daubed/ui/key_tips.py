"""The bound key, in parentheses, at the end of a command button's tooltip.

A button that runs a command with a key should say so where the user is
already looking: a key with no menu item, or one found only in Preferences, is
a key nobody uses. The Tools panel composes its own suffix (it also names cycle
partners); every other command button is bound here once by the window.

**Driven by `QEvent.ToolTipChange`, not by a "set tips through this helper"
rule.** Tips are written from many places: panels rewrite them on refusal and
on selection changes, and Qt itself copies a default action's tooltip back
onto its button on every `QAction.changed`. Nobody can route Qt's own write
through a helper, so a filter that notices any write and re-appends the key is
the only arrangement a future writer cannot forget. Qt sends the event on every
`setToolTip`, equal text included, and the composed text is recognised and left
alone, so re-appending does not recurse.

The key is dropped while the button is disabled (it would do nothing, and the
tip is then usually the reason), and the status tip is never touched, as in
the Tools panel: the status bar repeating the key reads as a stutter.
"""

from __future__ import annotations

from typing import Callable

from PyQt5 import sip
from PyQt5.QtCore import QEvent, QObject
from PyQt5.QtGui import QKeySequence
from PyQt5.QtWidgets import QWidget

from daubed.ui import command_registry


def key_suffix(pair: tuple[str, str]) -> str:
    """`'  (Ctrl+Shift+N)'`, `'  (X or F7)'`, or `''` when unbound.

    The one place the format lives: the Tools panel uses it too, so the two
    cannot drift apart.
    """
    described = command_registry.describe_keys(tuple(
        QKeySequence(key).toString(QKeySequence.NativeText) if key else "" for key in pair
    ))
    return f"  ({described})" if described else ""


class _Bound:
    __slots__ = ("button", "command", "base", "composed")

    def __init__(self, button, command) -> None:
        self.button = button
        self.command = command
        self.base = button.toolTip()
        self.composed: str | None = None


class KeyTips(QObject):
    """Keeps each bound button's tooltip ending in its command's key.

    `pair_for` maps a command id to its resolved `(primary, secondary)` pair.
    A button's command is an id, or a callable returning one when the button
    runs different commands by state (Layers' Merge).
    """

    def __init__(self, pair_for: Callable[[str], tuple[str, str]], parent=None) -> None:
        super().__init__(parent)
        self._pair_for = pair_for
        self._bound: dict[int, _Bound] = {}

    def bind(self, button: QWidget, command: str | Callable[[], str]) -> None:
        key = id(button)
        bound = self._bound.get(key)
        if bound is None:
            button.installEventFilter(self)
            button.destroyed.connect(lambda _=None, key=key: self._bound.pop(key, None))
            bound = self._bound[key] = _Bound(button, command)
        else:
            # A rebind keeps the base: the tip on the button already carries the key.
            bound.command = command
        self._compose(bound)

    def is_bound(self, button: QWidget) -> bool:
        return id(button) in self._bound

    def __len__(self) -> int:
        return len(self._bound)

    def refresh(self, command_id: str | None = None) -> None:
        """Recompose every bound button, or only those running `command_id`.

        A callable command is always recomposed: what it returns can change.
        """
        for bound in list(self._bound.values()):
            if sip.isdeleted(bound.button):
                continue
            if command_id is None or callable(bound.command) or bound.command == command_id:
                self._compose(bound)

    def eventFilter(self, watched, event) -> bool:
        kind = event.type()
        if kind in (QEvent.ToolTipChange, QEvent.EnabledChange):
            bound = self._bound.get(id(watched))
            if bound is not None and bound.button is watched:
                if kind == QEvent.ToolTipChange:
                    tip = watched.toolTip()
                    if tip == bound.composed:
                        return False
                    bound.base = tip
                self._compose(bound)
        return False

    def _compose(self, bound: _Bound) -> None:
        command = bound.command() if callable(bound.command) else bound.command
        suffix = ""
        if bound.base and bound.button.isEnabled():
            suffix = key_suffix(self._pair_for(command))
        bound.composed = bound.base + suffix
        if bound.button.toolTip() != bound.composed:
            bound.button.setToolTip(bound.composed)
