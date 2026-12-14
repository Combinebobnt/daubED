"""Destroying a widget for real at test teardown, and clearing simulated input.

Kept out of `conftest.py` so a fixture that has to shadow conftest's `window`
can share it by import, and so a test can check it without a fixture's
teardown in between.
"""


def flush_deferred_deletes(qapp) -> None:
    """Run every deletion `deleteLater` has posted and nothing has run yet.

    **`deleteLater` alone is a no-op in this suite.** Nothing runs an event
    loop, so the deletion is only ever posted, and every window the process
    has built stays in `QApplication.allWidgets()`. `apply_theme` repolishes
    every widget it finds there, so abandoned windows pile up behind every
    later themed test: measured 2026-09-23 on the editing-window and
    main-window pair, 29s with this flush and 78s without it. The same pile
    once segfaulted a run inside Qt's style machinery.

    conftest's autouse `flush_deferred_deletes` calls this after every test,
    so an inline `deleteLater()` is enough at the end of a test.
    """
    from PyQt5.QtCore import QEvent

    qapp.sendPostedEvents(None, QEvent.DeferredDelete)


def release_held_modifiers(qapp) -> None:
    """Clear the keyboard modifiers a simulated event left behind.

    **Under the offscreen platform `keyboardModifiers()` is not real keyboard
    state.** Measured: a `QTest.keyClick` or `mouseClick` carrying a modifier
    leaves it set after the event completes, until a later QTest key or click
    event changes it. A no-modifier key release clears it; a mouse move does
    not. So a test ending on an Alt click hands Alt to the next test on its
    worker, and a reader of the live modifiers there silently changes mode.
    """
    if not int(qapp.keyboardModifiers()):
        return
    from PyQt5.QtCore import Qt
    from PyQt5.QtTest import QTest
    from PyQt5.QtWidgets import QWidget

    # A throwaway widget: a key release reaches no shortcut and no real handler.
    target = QWidget()
    QTest.keyRelease(target, Qt.Key_Shift, Qt.NoModifier)
    target.deleteLater()


def top_level_addresses(qapp) -> set[int]:
    """The C++ address of every unparented top-level widget alive now.

    Keyed on the address, not `id()`: `topLevelWidgets()` can hand back a
    fresh wrapper for a widget it already returned once.
    """
    from PyQt5 import sip

    return {sip.unwrapinstance(w) for w in qapp.topLevelWidgets() if w.parent() is None}


def dispose_leaked_top_levels(qapp, before: set[int]) -> None:
    """Destroy every unparented top-level widget not in `before`.

    **A widget a test builds and drops is not freed by refcount** when a
    connected closure holds it in a cycle, so it waits for a cyclic GC pass,
    and one that fires while Qt is dispatching a palette change deletes a
    QWidget out from under that dispatch. That segfaulted a gate worker inside
    `apply_palette`. Destroying the leftovers here takes them out of reach.

    `parent() is None` rather than `isWindow()`: a combo's popup container is
    a window parented to its combo, and deleting it separately would leave the
    combo holding a dangling container.
    """
    from PyQt5 import sip

    for widget in qapp.topLevelWidgets():
        if widget.parent() is None and sip.unwrapinstance(widget) not in before:
            widget.deleteLater()
    flush_deferred_deletes(qapp)


def dispose(qapp, widget) -> None:
    """`deleteLater`, then destroy it now rather than at the test's end.

    For a fixture's teardown, and for a test that needs the widget gone
    before it carries on.
    """
    widget.deleteLater()
    flush_deferred_deletes(qapp)
