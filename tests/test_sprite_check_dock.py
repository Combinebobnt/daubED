"""Image > Sprite Check: the dock, the canvas marks, going to a finding and
Fix. The rules themselves are `test_sprite_check.py`'s, whose pictures these
reuse: the planted ball's stray sits at (21, 21), its pinhole at (10, 13),
its orphan at (14, 16) and its doubled corner's mark at (15, 6)."""

from __future__ import annotations

import contextlib
import json

import numpy as np
import pytest
from PyQt5.QtCore import QEvent, QPointF, QSettings, Qt
from PyQt5.QtGui import QMouseEvent
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication

from daubed.core import sprite_check
from daubed.core.geometry import Rect
from daubed.core.layer import Layer, next_uid
from daubed.core.layer_tree import LayerGroup
from daubed.core.progress import NULL_PROGRESS, CancelAfter
from daubed.tools.base import layer_refusal
from daubed.ui import progress, prompts
from daubed.ui.main_window import (
    SPRITE_CHECK_NOTHING_MESSAGE,
    SPRITE_CHECK_STALE_MESSAGE,
    MainWindow,
)
from daubed.ui.settings import KEY_SPRITE_CHECK_RULES, WindowSettings
from daubed.ui.sprite_check_dock import (
    NO_FINDING_TIP,
    SPRITE_CHECK_OBJECT_NAME,
    STALE_TEXT,
    STALE_TIP,
)
from tests.qt_teardown import dispose
from tests.test_sprite_check import HALF, SHADES, build, planted_ball

STRAY, PINHOLE, ORPHAN, CORNER = (21, 21), (10, 13), (14, 16), (15, 6)


@pytest.fixture
def window(qapp, prompt, quit_many_prompt):
    """Shown, so the dock's `visibilityChanged` really fires."""
    win = MainWindow()
    win.show()
    QApplication.setActiveWindow(win)
    QTest.qWaitForWindowExposed(win)
    yield win
    prompt.answer = prompts.Decision.DISCARD
    quit_many_prompt.choice = prompts.QuitChoice.REVIEW
    win.close()
    dispose(qapp, win)


@pytest.fixture
def settings(tmp_path):
    return WindowSettings(QSettings(str(tmp_path / "daubED.ini"), QSettings.IniFormat))


@pytest.fixture
def checks(monkeypatch):
    """Every `check` the window runs, still checking."""
    calls = []
    real = sprite_check.check

    def spy(*args, **kwargs):
        calls.append(args)
        return real(*args, **kwargs)

    monkeypatch.setattr(sprite_check, "check", spy)
    return calls


def _planted(kind="indexed", extra=()):
    picture, _where = planted_ball()
    for (x, y), code in extra:
        picture[y, x] = code
    return build(picture, kind)


def _open(window, document, *, via_menu=True):
    window._adopt_document(document, None)
    if via_menu:
        window._actions["image-sprite-check"].trigger()
    else:
        window.sprite_check_dock.toggleViewAction().trigger()
    QApplication.processEvents()
    _settle(window)
    return window.sprite_check_dock


def _settle(window) -> None:
    """Fire the debounce now, as its timeout would."""
    timer = window._sprite_check_timer
    if timer.isActive():
        timer.stop()
        timer.timeout.emit()


def _stroke(window, qapp, points, colour=1):
    """A real pencil stroke through the canvas's mouse handlers."""
    window.select_tool("pencil")
    window.palette_panel.strip.set_selected(colour)
    canvas = window.canvas

    def event(kind, point, button, buttons):
        at = QPointF(canvas.mapFromScene(QPointF(point[0] + 0.5, point[1] + 0.5)))
        return QMouseEvent(kind, at, button, buttons, Qt.NoModifier)

    canvas.mousePressEvent(event(QEvent.MouseButtonPress, points[0], Qt.LeftButton, Qt.LeftButton))
    try:
        for point in points[1:]:
            canvas.mouseMoveEvent(event(QEvent.MouseMove, point, Qt.NoButton, Qt.LeftButton))
    finally:
        canvas.mouseReleaseEvent(
            event(QEvent.MouseButtonRelease, points[-1], Qt.LeftButton, Qt.NoButton)
        )
    qapp.processEvents()


def _finding(dock, rule_id, at):
    result = dock.report.result(rule_id)
    return next(f for f in result.findings if tuple(int(v) for v in f.pixels[0]) == at)


def _select(dock, rule_id, at):
    finding = _finding(dock, rule_id, at)
    assert dock.select_finding(finding)
    return finding


def _texts(dock):
    return [dock.rule_item(rule.id).text(0) for rule in sprite_check.RULES]


# Showing it, and checking only while on show.


def test_the_image_menu_shows_the_dock_in_front_and_checks_the_active_layer(window):
    action = window._actions["image-sprite-check"]
    assert action.text().replace("&", "") == "Sprite Check..."
    assert action.statusTip()
    dock = _open(window, _planted())
    assert dock.objectName() == SPRITE_CHECK_OBJECT_NAME
    assert dock.isVisible() and not dock.visibleRegion().isEmpty()
    assert window.tabifiedDockWidgets(window.history_panel).count(dock) == 1
    assert dock.headline.text() == 'Layer "Sprite": 4 findings'
    assert _texts(dock) == [
        "Stray pixels (1)",
        "Pinholes (1)",
        "Semi-transparent pixels (clean)",
        "Orphan pixels (1)",
        "Doubled corners (1)",
    ]
    stray = dock.rule_item("stray").child(0)
    assert stray.text(0) == "Warning: 1 pixel at 21, 21, apart from the sprite"
    rects, current = window.canvas.check_marks
    assert sorted((r.x, r.y) for r in rects) == sorted([STRAY, PINHOLE, ORPHAN, CORNER])
    assert current is None


def test_the_panels_toggle_shows_it_and_a_stroke_rechecks_after_the_debounce(
    window, qapp, checks
):
    dock = _open(window, _planted(), via_menu=False)
    assert dock.isVisible() and not dock.visibleRegion().isEmpty()
    assert len(checks) == 1
    assert dock.report.result("stray").total == 1

    window.canvas.zoom_actual()
    window.canvas.center_on_image()
    qapp.processEvents()
    _stroke(window, qapp, [(2, 22)])  # a second speck, far from the ball
    assert len(checks) == 1, "waits for the debounce"
    assert not dock.fix_button.isEnabled() and dock.fix_button.toolTip() == STALE_TIP
    _settle(window)
    assert len(checks) == 2
    assert dock.report.result("stray").total == 2
    assert dock.headline.text() == 'Layer "Sprite": 5 findings'


def test_hidden_or_tabbed_behind_history_it_neither_checks_nor_marks(window, qapp, checks):
    window._adopt_document(_planted(), None)
    window.canvas.zoom_actual()
    window.canvas.center_on_image()
    qapp.processEvents()
    dock = window.sprite_check_dock
    _stroke(window, qapp, [(2, 22)])
    assert not window._sprite_check_timer.isActive()
    _settle(window)
    assert checks == []
    assert window.canvas.check_marks == ([], None)

    dock.toggleViewAction().trigger()
    qapp.processEvents()
    _settle(window)
    assert len(checks) == 1
    assert window.canvas.check_marks[0]

    # Behind History: still `isVisible()`, but not on show.
    window.history_panel.raise_()
    qapp.processEvents()
    assert dock.isVisible() and dock.visibleRegion().isEmpty()
    assert window.canvas.check_marks == ([], None)
    _stroke(window, qapp, [(3, 22)])
    assert not window._sprite_check_timer.isActive()
    _settle(window)
    assert len(checks) == 1

    dock.raise_()
    qapp.processEvents()
    _settle(window)
    assert len(checks) == 2
    assert dock.report.result("stray").total == 2
    assert window.canvas.check_marks[0]


def test_closing_the_document_empties_the_list_and_takes_the_marks_down(window, qapp):
    dock = _open(window, _planted())
    window.close_file()
    qapp.processEvents()
    _settle(window)
    assert dock.headline.text() == sprite_check.NO_DOCUMENT_HEADLINE
    assert _texts(dock)[0] == "Stray pixels"
    assert dock.rule_item("stray").childCount() == 0
    assert window.canvas.check_marks == ([], None)


def test_over_the_budget_it_reads_out_of_date_until_check_now(window, qapp, checks, monkeypatch):
    monkeypatch.setattr(sprite_check, "AUTO_CHECK_PIXELS", 24 * 24 - 1)
    opened = []

    @contextlib.contextmanager
    def fake_progress(parent, title, **_kwargs):
        opened.append(title)
        yield NULL_PROGRESS

    monkeypatch.setattr(progress, "open_progress", fake_progress)
    dock = _open(window, _planted(), via_menu=False)
    assert checks == []
    assert dock.is_out_of_date
    assert dock.stale_label.isVisible() and dock.stale_label.text() == STALE_TEXT
    assert dock.check_button.isEnabled()
    assert not dock.fix_button.isEnabled()

    QTest.mouseClick(dock.check_button, Qt.LeftButton)
    assert opened == ["Sprite Check"]
    assert len(checks) == 1
    assert not dock.is_out_of_date and not dock.stale_label.isVisible()
    assert not dock.check_button.isEnabled()
    assert dock.report.result("stray").total == 1
    assert window.canvas.check_marks[0]

    # An edit puts it back out of date rather than checking, and takes the
    # marks down: they would box pixels the edit may have changed.
    _stroke(window, qapp, [(2, 22)])
    _settle(window)
    assert len(checks) == 1 and dock.is_out_of_date
    assert dock.report.result("stray").total == 1
    assert window.canvas.check_marks == ([], None)

    # Nor another layer's.
    document = window.document
    document.layers.append(Layer(pixels=document.layers[0].pixels.copy(), name="Two"))
    window.layers_panel.set_document(document)
    window.layers_panel.select_layer(1)
    assert window.canvas.check_marks == ([], None)
    _settle(window)
    assert len(checks) == 1 and dock.is_out_of_date
    assert dock.report is None and dock.rule_item("stray").childCount() == 0
    QTest.mouseClick(dock.check_button, Qt.LeftButton)
    assert dock.headline.text() == 'Layer "Two": 5 findings'
    assert window.canvas.check_marks[0]

    # Another document's rows are not kept under the banner.
    window._adopt_document(_planted("truecolour"), None)
    _settle(window)
    assert len(checks) == 2 and dock.is_out_of_date
    assert dock.report is None and dock.rule_item("stray").childCount() == 0
    assert window.canvas.check_marks == ([], None)


def test_a_cancelled_check_now_stays_out_of_date(window, checks, monkeypatch):
    monkeypatch.setattr(sprite_check, "AUTO_CHECK_PIXELS", 10)

    @contextlib.contextmanager
    def cancelled(parent, title, **_kwargs):
        yield CancelAfter(2)

    monkeypatch.setattr(progress, "open_progress", cancelled)
    dock = _open(window, _planted(), via_menu=False)
    dock.check_button.click()
    assert len(checks) == 1
    assert dock.is_out_of_date and dock.report is None
    assert dock.check_button.isEnabled()


def test_the_selected_row_and_collapsed_rules_survive_a_recheck(window, qapp):
    dock = _open(window, _planted())
    chosen = _select(dock, "pinholes", PINHOLE)
    dock.rule_item("orphans").setExpanded(False)
    assert window.canvas.check_marks[1] == chosen.rect

    window.check_sprite_now()
    assert dock.report.result("pinholes").findings[0] is not chosen
    assert dock.current_finding is not None
    assert dock.current_finding.rect == chosen.rect
    assert not dock.rule_item("orphans").isExpanded()
    assert dock.rule_item("stray").isExpanded()
    assert window.canvas.check_marks[1] == chosen.rect


@pytest.mark.parametrize("gesture", ["double-click", "enter"])
def test_going_to_a_finding_centres_the_canvas_at_the_current_zoom(window, qapp, gesture):
    dock = _open(window, _planted())
    canvas = window.canvas
    canvas.zoom_actual()
    for _ in range(4):
        canvas.zoom_in()
    canvas.centerOn(0.0, 0.0)
    qapp.processEvents()
    scale = canvas.scale
    centre = canvas.viewport().rect().center()
    before = canvas.mapToScene(centre)
    finding = _select(dock, "stray", STRAY)
    item = dock.tree.currentItem()
    if gesture == "double-click":
        dock.tree.scrollToItem(item)
        where = dock.tree.visualItemRect(item).center()
        viewport = dock.tree.viewport()
        # A real double-click's sequence: the view ignores one with no press first.
        QTest.mouseClick(viewport, Qt.LeftButton, Qt.NoModifier, where)
        QTest.mouseDClick(viewport, Qt.LeftButton, Qt.NoModifier, where)
        QTest.mouseRelease(viewport, Qt.LeftButton, Qt.NoModifier, where)
    else:
        QTest.keyClick(dock.tree, Qt.Key_Return)
    qapp.processEvents()
    after = canvas.mapToScene(centre)
    assert canvas.scale == scale, "never zooms"
    assert (before - after).manhattanLength() > 4
    assert abs(after.x() - (finding.rect.x + 0.5)) <= 1.0
    assert abs(after.y() - (finding.rect.y + 0.5)) <= 1.0


def test_unchecking_a_rule_stores_only_that_entry_and_a_relaunch_keeps_it(
    qapp, settings, prompt
):
    first = MainWindow(settings=settings)
    try:
        dock = first.sprite_check_dock
        first._adopt_document(_planted(), None)
        first.show_sprite_check()
        dock.rule_item("orphans").setCheckState(0, Qt.Unchecked)
        assert settings.sprite_check_rules == {"orphans": False}
        assert json.loads(settings.backend.value(KEY_SPRITE_CHECK_RULES)) == {"orphans": False}
        assert dock.rule_item("orphans").text(0) == "Orphan pixels (off)"
        assert dock.rule_item("orphans").childCount() == 0
        first.check_sprite_now()
        assert not first.sprite_check_dock.report.result("orphans").enabled
        # Back on is the default again, so nothing is stored.
        dock.rule_item("orphans").setCheckState(0, Qt.Checked)
        assert settings.backend.value(KEY_SPRITE_CHECK_RULES) is None
        dock.rule_item("doubled_corners").setCheckState(0, Qt.Unchecked)
    finally:
        prompt.answer = prompts.Decision.DISCARD
        first.close()
        dispose(qapp, first)

    second = MainWindow(settings=settings)
    try:
        dock = second.sprite_check_dock
        assert dock.rule_item("doubled_corners").checkState(0) == Qt.Unchecked
        assert dock.rule_item("orphans").checkState(0) == Qt.Checked
        second._adopt_document(_planted(), None)
        second.show_sprite_check()
        assert not dock.report.result("doubled_corners").enabled
        assert dock.report.result("orphans").total == 1
        rects, _ = second.canvas.check_marks
        assert (CORNER[0], CORNER[1]) not in [(r.x, r.y) for r in rects]
    finally:
        prompt.answer = prompts.Decision.DISCARD
        second.close()
        dispose(qapp, second)


def test_a_selected_group_says_select_a_layer_and_marks_nothing(window, qapp):
    document = _planted()
    group = LayerGroup(next_uid(), "Group")
    document.layers[0].set_group(group.uid)
    document.layer_groups = (group,)
    dock = _open(window, document)
    assert window.canvas.check_marks[0]
    document.active_group = group.uid
    window.layers_panel.active_layer_changed.emit()
    _settle(window)
    assert dock.headline.text() == sprite_check.NO_LAYER_HEADLINE
    assert not dock.report.checked
    assert window.canvas.check_marks == ([], None)


def test_a_hidden_layer_is_checked_and_the_headline_says_so(window):
    document = _planted()
    document.layers[0].visible = False
    dock = _open(window, document)
    assert dock.headline.text() == 'Layer "Sprite" (hidden): 4 findings'


# Fix.


def test_fix_writes_one_undo_step_that_undo_and_redo_restore_exactly(window, qapp):
    dock = _open(window, _planted())
    document = window.document
    before = document.layers[0].pixels.copy()
    depth = len(document.history.undo_items())
    _select(dock, "stray", STRAY)
    assert dock.fix_button.isEnabled()
    assert dock.fix_button.toolTip() == "Clear to transparent. One step, undone with Undo."

    QTest.mouseClick(dock.fix_button, Qt.LeftButton)
    items = document.history.undo_items()
    assert len(items) == depth + 1
    assert items[-1].description == "Fix Stray Pixels"
    fixed = document.layers[0].pixels.copy()
    assert fixed[STRAY[1], STRAY[0]] == 5  # the transparent index, not 0
    changed = np.argwhere(fixed != before)
    assert [tuple(p) for p in changed] == [(STRAY[1], STRAY[0])]
    assert window.windowTitle().startswith("*")

    _settle(window)
    assert dock.report.result("stray").total == 0
    assert dock.rule_item("stray").text(0) == "Stray pixels (clean)"
    assert STRAY not in [(r.x, r.y) for r in window.canvas.check_marks[0]]

    window.undo()
    assert np.array_equal(document.layers[0].pixels, before)
    window.redo()
    assert np.array_equal(document.layers[0].pixels, fixed)


@pytest.mark.parametrize("kind", ["indexed", "truecolour"])
def test_fix_all_of_n_writes_one_item_and_the_recheck_drops_the_rows(window, kind):
    document = _planted(kind, extra=[((2, 22), SHADES[2]), ((22, 2), SHADES[2])])
    dock = _open(window, document)
    assert dock.report.result("stray").total == 3
    button = dock.fix_all_buttons["stray"]
    assert button.isEnabled()
    assert button.toolTip() == "Clear to transparent, all 3 at once. One step, undone with Undo."
    depth = len(document.history.undo_items())

    button.click()
    items = document.history.undo_items()
    assert len(items) == depth + 1
    assert items[-1].description == "Fix 3 Stray Pixels"
    _settle(window)
    assert dock.report.result("stray").total == 0
    assert "stray" not in dock.fix_all_buttons


def test_a_stale_report_writes_nothing(window, qapp):
    """Edit the layer, then Fix before the debounce re-checks."""
    dock = _open(window, _planted())
    document = window.document
    window.canvas.zoom_actual()
    window.canvas.center_on_image()
    qapp.processEvents()
    finding = _select(dock, "stray", STRAY)
    _stroke(window, qapp, [(2, 22)])
    assert window._sprite_check_timer.isActive()
    assert not dock.fix_button.isEnabled() and dock.fix_button.toolTip() == STALE_TIP
    assert dock.fix_all_buttons["stray"].toolTip() == STALE_TIP
    pixels = document.layers[0].pixels.copy()
    depth = len(document.history.undo_items())

    assert window.fix_sprite_check("stray", finding) is False
    assert window.fix_sprite_check("stray", None) is False
    assert len(document.history.undo_items()) == depth
    assert np.array_equal(document.layers[0].pixels, pixels)
    assert window.status_message == SPRITE_CHECK_STALE_MESSAGE


def _hide_in_group(document):
    group = LayerGroup(next_uid(), "Hidden group", visible=False)
    document.layers[0].set_group(group.uid)
    document.layer_groups = (group,)


@pytest.mark.parametrize("refusal", ["locked", "hidden", "hidden group"])
def test_a_layer_that_refuses_pixels_is_left_alone_and_says_why(window, refusal):
    dock = _open(window, _planted())
    document = window.document
    if refusal == "locked":
        document.layers[0].locked = True
    elif refusal == "hidden":
        document.layers[0].visible = False
    else:
        _hide_in_group(document)
    reason = layer_refusal(document.active_layer, document)
    assert reason
    pixels = document.layers[0].pixels.copy()
    depth = len(document.history.undo_items())
    _select(dock, "stray", STRAY)

    dock.fix_button.click()
    assert len(document.history.undo_items()) == depth
    assert np.array_equal(document.layers[0].pixels, pixels)
    assert window.status_message == reason


def _pending_shape(window, qapp, start, end, colour=11):
    from tests.test_main_window import _drag_on_canvas

    window.select_tool("shapes")
    window.palette_panel.strip.set_selected(colour)
    _drag_on_canvas(window, qapp, Qt.LeftButton, start, end)
    assert window.canvas.tool_is_live


def test_a_live_tools_content_lands_before_the_fix(window, qapp, checks):
    """Landing the shape moves the layer on, so the Fix checks again first."""
    dock = _open(window, _planted())
    document = window.document
    finding = _select(dock, "stray", STRAY)
    _pending_shape(window, qapp, (1, 19), (3, 22))
    depth = len(document.history.undo_items())
    checked = len(checks)

    assert window.fix_sprite_check("stray", finding) is True
    assert len(checks) == checked + 1
    items = document.history.undo_items()
    assert len(items) == depth + 2
    assert items[-1].description == "Fix Stray Pixels"
    assert not window.canvas.tool_is_live
    assert document.layers[0].pixels[STRAY[1], STRAY[0]] == 5
    assert document.layers[0].pixels[19, 1] == 11


def test_fix_all_after_a_live_tool_leaves_a_landed_speck_the_list_never_showed(window, qapp):
    """A two-pixel shape lands as a new stray; Fix all reaches only listed rows."""
    dock = _open(window, _planted())
    document = window.document
    _pending_shape(window, qapp, (1, 1), (1, 2))
    depth = len(document.history.undo_items())

    assert window.fix_sprite_check("stray", None) is True
    items = document.history.undo_items()
    assert len(items) == depth + 2
    assert items[-1].description == "Fix Stray Pixels"
    assert document.layers[0].pixels[STRAY[1], STRAY[0]] == 5
    assert document.layers[0].pixels[1, 1] == 11
    _settle(window)
    assert [tuple(int(v) for v in f.pixels[0]) for f in dock.report.result("stray").findings] == [
        (1, 1)
    ]


def test_a_fix_whose_finding_a_landed_shape_swallowed_says_so(window, qapp):
    """The landed shape joins the stray into a big piece, so nothing is left to fix."""
    dock = _open(window, _planted())
    document = window.document
    finding = _select(dock, "stray", STRAY)
    _pending_shape(window, qapp, (19, 19), (22, 22))
    depth = len(document.history.undo_items())

    assert window.fix_sprite_check("stray", finding) is False
    assert len(document.history.undo_items()) == depth + 1
    assert window.status_message == SPRITE_CHECK_NOTHING_MESSAGE


def test_fix_greys_with_a_tip_when_the_row_has_no_fix_or_nothing_is_selected(window):
    dock = _open(window, _planted(extra=[((2, 22), HALF)]))
    assert not dock.fix_button.isEnabled()
    assert dock.fix_button.toolTip() == NO_FINDING_TIP
    finding = _select(dock, "semi_transparent", (2, 22))
    assert not finding.fixable
    assert not dock.fix_button.isEnabled()
    assert "Alpha Threshold" in dock.fix_button.toolTip()
    assert "semi_transparent" not in dock.fix_all_buttons
    _select(dock, "orphans", ORPHAN)
    assert dock.fix_button.isEnabled()


def test_a_palette_change_makes_the_report_stale(window):
    dock = _open(window, _planted())
    document = window.document
    finding = _select(dock, "stray", STRAY)
    entries = document.palette.entries.copy()
    entries[11] = (1, 2, 3, 255)
    document.palette = type(document.palette)(entries=entries, trns_length=len(entries))
    depth = len(document.history.undo_items())
    assert window.fix_sprite_check("stray", finding) is False
    assert len(document.history.undo_items()) == depth


def test_a_pinhole_fix_fills_with_the_surround(window):
    dock = _open(window, _planted("truecolour"))
    document = window.document
    _select(dock, "pinholes", PINHOLE)
    dock.fix_button.click()
    assert document.history.undo_items()[-1].description == "Fix Pinholes"
    assert document.layers[0].pixels[PINHOLE[1], PINHOLE[0], 3] == 255
    _settle(window)
    assert dock.report.result("pinholes").total == 0


# The canvas side.


def test_marks_paint_and_a_new_document_takes_them_down(window, qapp):
    from tests.test_canvas_widget import render_to_image

    dock = _open(window, _planted())
    canvas = window.canvas
    canvas.zoom_actual()
    canvas.center_on_image()
    qapp.processEvents()
    marked = render_to_image(canvas)
    dock.hide()
    qapp.processEvents()
    assert canvas.check_marks == ([], None)
    plain = render_to_image(canvas)
    assert marked != plain

    canvas.set_check_marks([Rect(1, 1, 1, 1)])
    canvas.set_document(_planted())
    assert canvas.check_marks == ([], None)
