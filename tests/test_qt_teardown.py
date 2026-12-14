"""The shared window teardown really destroys what it is handed.

Checked directly rather than through a fixture's teardown, where a leak
passes silently: the symptom is only a later, slower or crashing test in
another file.
"""

from PyQt5 import sip
from PyQt5.QtWidgets import QWidget

from daubed.ui.main_window import MainWindow
from tests.qt_teardown import dispose, flush_deferred_deletes


def test_a_disposed_window_is_destroyed(qapp, prompt):
    win = MainWindow()
    win.close()
    dispose(qapp, win)
    assert sip.isdeleted(win)


def test_the_teardown_flush_runs_a_bare_delete_later(qapp):
    # What conftest's autouse fixture relies on: an inline `deleteLater()`
    # followed by the flush, with no event loop in between.
    widget = QWidget()
    widget.deleteLater()
    assert not sip.isdeleted(widget)
    flush_deferred_deletes(qapp)
    assert sip.isdeleted(widget)


def test_a_dropped_top_level_is_destroyed_and_an_earlier_one_kept(qapp):
    # The cycle is what keeps a dropped widget alive past refcount; the
    # children check that only the unparented root is deleted directly.
    from PyQt5.QtCore import Qt

    from tests.qt_teardown import dispose_leaked_top_levels, top_level_addresses

    kept = QWidget()
    before = top_level_addresses(qapp)

    leaked = QWidget()
    leaked.cycle = leaked
    child = QWidget(leaked)
    popup = QWidget(leaked, Qt.Popup)

    dispose_leaked_top_levels(qapp, before)

    assert sip.isdeleted(leaked)
    assert sip.isdeleted(child)
    assert sip.isdeleted(popup)
    assert not sip.isdeleted(kept)
    assert kept in qapp.allWidgets()
    kept.deleteLater()


def test_a_modifier_left_by_a_simulated_key_is_released(qapp):
    from PyQt5.QtCore import Qt
    from PyQt5.QtTest import QTest

    from tests.qt_teardown import release_held_modifiers

    widget = QWidget()
    QTest.keyClick(widget, Qt.Key_A, Qt.AltModifier)
    # The premise: offscreen keeps the modifier after the click completes.
    assert qapp.keyboardModifiers() == Qt.AltModifier
    release_held_modifiers(qapp)
    assert int(qapp.keyboardModifiers()) == 0
    widget.deleteLater()
