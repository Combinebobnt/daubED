"""Addon window hooks: the host a hook is handed, the change feed, the Addons
menu, and the rollback and leak checks the new registry joins."""

from __future__ import annotations

import sys

import numpy as np
import pytest
from PyQt5.QtCore import QSettings
from PyQt5.QtGui import QKeySequence
from PyQt5.QtWidgets import QAction, QPlainTextEdit

from daubed import addons
from daubed.app import addon_registries
from daubed.hooks import WINDOW_HOOKS, WindowHook
from daubed.io import png_doc
from daubed.ui import command_registry, diagnostics
from daubed.ui.addon_host import CLOSED, CONTENT, SWITCHED, AddonEvent
from tests.test_editing_window import PAINT_INDEX, _document, stroke


@pytest.fixture
def register_hook():
    """File a window hook, dropping every one at teardown."""

    def register(name, on_ready):
        WINDOW_HOOKS.register(WindowHook(name, on_ready))

    yield register
    WINDOW_HOOKS.reset_addons()


@pytest.fixture
def host(window, register_hook):
    """The host a registered hook receives from `run_addon_hooks`."""
    received = []
    register_hook("probe", received.append)
    window.run_addon_hooks()
    assert len(received) == 1
    return received[0]


def _open(window, tmp_path, stem="sprite"):
    path = tmp_path / f"{stem}.png"
    png_doc.save(_document(), path)
    assert window.load_path(path)
    window.palette_panel.strip.set_selected(PAINT_INDEX)
    return window.addon_active_uid()


@pytest.fixture
def events(window, host, tmp_path):
    """One document open, then a subscriber recording from there on."""
    _open(window, tmp_path)
    seen: list[AddonEvent] = []
    host.subscribe(seen.append)
    return seen


# ----------------------------------------------------------------------
# The host
# ----------------------------------------------------------------------


def test_a_registered_hook_gets_a_working_host(window, host, tmp_path):
    assert host.name == "probe"
    assert host.parent_widget is window
    assert host.active_document() is None
    assert host.active_uid() is None

    uid = _open(window, tmp_path)

    assert host.active_document() is window.document
    assert host.active_uid() == uid


def test_the_hooks_run_once(window, register_hook):
    calls = []
    register_hook("counted", calls.append)
    window.run_addon_hooks()
    window.run_addon_hooks()
    assert len(calls) == 1


def test_a_raising_hook_is_reported_and_the_next_still_runs(window, register_hook):
    def broken(host):
        raise RuntimeError("no lesson today")

    later = []
    register_hook("broken", broken)
    register_hook("later", later.append)

    window.run_addon_hooks()

    assert len(later) == 1
    assert window._addon_failures == [
        "broken (on_window_ready): RuntimeError: no lesson today"
    ]
    text = diagnostics.diagnostics_text("0.0.0", window._addon_failures)
    assert "Addon hook failed: broken (on_window_ready)" in text


def test_open_path_opens_quietly(window, host, tmp_path):
    path = tmp_path / "lesson.png"
    png_doc.save(_document(), path)
    assert host.open_path(path) is True
    assert window._path == path
    assert host.open_path(tmp_path / "missing.png") is False


def test_open_document_makes_it_active_with_an_empty_undo_stack(window, host, tmp_path):
    _open(window, tmp_path)
    first = window.document
    built = _document()

    uid = host.open_document(built)

    assert window.document is built
    assert host.active_uid() == uid
    assert window.document is not first
    assert not built.history.can_undo
    assert not window._actions["edit-undo"].isEnabled()


# ----------------------------------------------------------------------
# The change feed
# ----------------------------------------------------------------------


def test_a_stroke_fires_one_content_event(window, events):
    stroke(window, [(1, 1), (4, 1)])
    assert events == [AddonEvent(CONTENT, window.addon_active_uid())]


def test_an_operation_fires_one_content_event(window, events):
    window._apply_operation("invert", {})
    assert events == [AddonEvent(CONTENT, window.addon_active_uid())]


def test_undo_and_redo_each_fire_one_content_event(window, events):
    stroke(window, [(1, 1), (4, 1)])
    del events[:]
    window._actions["edit-undo"].trigger()
    assert len(events) == 1
    window._actions["edit-redo"].trigger()
    assert events == [AddonEvent(CONTENT, window.addon_active_uid())] * 2


def test_a_layer_change_fires_one_content_event(window, events):
    window.add_layer()
    assert events == [AddonEvent(CONTENT, window.addon_active_uid())]


def test_a_document_switch_fires_one_switched_event(window, events, tmp_path):
    first = window.addon_active_uid()
    second = _open(window, tmp_path, "second")
    assert events == [AddonEvent(SWITCHED, second)]

    window.activate_document(0)

    assert events == [AddonEvent(SWITCHED, second), AddonEvent(SWITCHED, first)]


# Control: reverted by removing the `state != self._state` test in
# `ChangeFeed.observe`; this goes red.
def test_choosing_a_tool_fires_nothing(window, events):
    window.select_tool("eraser")
    window.select_tool("pencil")
    assert events == []


def test_closing_a_document_fires_closed(window, events):
    uid = window.addon_active_uid()
    window.close_document(0)
    assert events == [AddonEvent(CLOSED, uid)]


def test_a_raising_subscriber_never_breaks_the_edit(window, host, events):
    calls = []

    def broken(event):
        calls.append(event)
        raise ValueError("grader crashed")

    host.subscribe(broken)
    before = window.document.layers[0].pixels.copy()

    stroke(window, [(1, 1), (4, 1)])
    stroke(window, [(1, 3), (4, 3)])

    assert (window.document.layers[0].pixels[1, 1:5] == PAINT_INDEX).all()
    assert (window.document.layers[0].pixels[3, 1:5] == PAINT_INDEX).all()
    assert len(calls) == 1
    assert len(events) == 2
    assert window._addon_failures == [
        "probe (change subscriber): ValueError: grader crashed"
    ]
    window._actions["edit-undo"].trigger()
    window._actions["edit-undo"].trigger()
    assert (window.document.layers[0].pixels == before).all()


def test_unsubscribe_stops_delivery(window, host, tmp_path):
    _open(window, tmp_path)
    seen = []
    stop = host.subscribe(seen.append)
    stop()
    stroke(window, [(1, 1), (4, 1)])
    assert seen == []


# Control: reverted by removing the membership guard before `remove` in
# `ChangeFeed._deliver`; this goes red.
def test_a_subscriber_that_unsubscribes_then_raises_never_breaks_the_edit(
    window, host, tmp_path
):
    _open(window, tmp_path)
    stops = []

    def closes_its_panel(event):
        stops[0]()
        raise RuntimeError("panel already gone")

    stops.append(host.subscribe(closes_its_panel))

    window._apply_operation("invert", {})

    assert window.document.history.can_undo
    assert window._addon_failures == [
        "probe (change subscriber): RuntimeError: panel already gone"
    ]


# Control: reverted by removing the `_update_document_actions` call from
# `_close_entries_unasked`'s background branch; this goes red.
def test_closing_a_background_document_fires_closed_at_once(window, events, tmp_path):
    first = window.addon_active_uid()
    second = _open(window, tmp_path, "second")
    del events[:]

    window.close_document(0)

    assert events == [AddonEvent(CLOSED, first)]
    assert window.addon_active_uid() == second


# Control: reverted by removing `_holds_addon_feed` from `_with_entry_active`;
# this goes red.
def test_saving_a_background_document_sends_no_switch(window, events, tmp_path):
    first = window.addon_active_uid()
    second = _open(window, tmp_path, "second")
    del events[:]

    assert window._save_entry(first)

    assert window.addon_active_uid() == second
    assert [event for event in events if event.kind == SWITCHED] == []


def test_save_all_sends_no_switch(window, events, tmp_path):
    stroke(window, [(1, 1), (4, 1)])
    _open(window, tmp_path, "second")
    stroke(window, [(1, 1), (4, 1)])
    del events[:]

    # Through the action, which hands the slot `checked`.
    window._actions["file-save-all"].trigger()

    assert [event for event in events if event.kind == SWITCHED] == []


def test_save_batch_as_sends_no_switch(window, events, tmp_path, monkeypatch):
    from PyQt5.QtWidgets import QDialog

    from daubed.ui import main_window

    stroke(window, [(1, 1), (4, 1)])
    _open(window, tmp_path, "second")
    stroke(window, [(1, 1), (4, 1)])
    out = tmp_path / "out"
    out.mkdir()

    class Accepting(main_window.BatchSaveDialog):
        def exec_(self):
            self.all_radio.setChecked(True)
            self.folder_edit.setText(str(out))
            return QDialog.Accepted

    monkeypatch.setattr(main_window, "BatchSaveDialog", Accepting)
    del events[:]

    window._actions["file-save-batch"].trigger()

    assert len(list(out.iterdir())) == 2
    assert [event for event in events if event.kind == SWITCHED] == []


# Control: reverted by delivering straight from `observe` with no queue; this
# goes red.
def test_a_subscriber_opening_a_document_keeps_everyone_in_order(window, host, tmp_path):
    first = _open(window, tmp_path)
    later: list[AddonEvent] = []
    opened = []

    def opens_once(event):
        if not opened:
            opened.append(host.open_document(_document()))

    host.subscribe(opens_once)
    host.subscribe(later.append)

    stroke(window, [(1, 1), (4, 1)])

    assert later == [AddonEvent(CONTENT, first), AddonEvent(SWITCHED, opened[0])]


def test_a_hook_registering_another_hook_does_not_stop_startup(window, register_hook):
    ran = []

    def greedy(host):
        WINDOW_HOOKS.register(WindowHook("late", ran.append))

    register_hook("greedy", greedy)
    register_hook("after", ran.append)

    window.run_addon_hooks()

    assert len(ran) == 1
    assert window._addon_failures == []


def test_open_document_refuses_one_already_open(window, host, tmp_path):
    _open(window, tmp_path)
    with pytest.raises(ValueError, match="already open"):
        host.open_document(window.document)


def test_a_failure_reaches_an_already_built_diagnostics_window(window, host):
    window.show_diagnostics()
    first = window._diagnostics_dialog

    def broken():
        raise KeyError("lesson")

    host.add_menu_action("broken", "Broken", "Breaks.", broken).trigger()
    assert window._diagnostics_dialog is first

    window.show_diagnostics()

    assert window._diagnostics_dialog is not first
    editor = window._diagnostics_dialog.findChild(QPlainTextEdit)
    assert "Addon hook failed: probe (menu broken)" in editor.toPlainText()
    window._diagnostics_dialog.close()


# ----------------------------------------------------------------------
# put_layer: the one write
# ----------------------------------------------------------------------


def _fill(window, value=PAINT_INDEX):
    document = window.document
    return np.full((document.size.h, document.size.w), value, np.uint8)


def _layer_names(document):
    return [layer.name for layer in document.layers]


def test_put_layer_adds_an_undoable_layer_to_the_active_document(window, host, events):
    work = window.document.active_layer

    assert host.put_layer("fill", _fill(window), description="Fill from Lines") == "added"

    assert _layer_names(window.document) == ["Background", "fill"]
    assert window.document.active_layer is work
    assert window._actions["edit-undo"].text().replace("&", "") == "Undo Fill from Lines"
    assert [event.kind for event in events] == [CONTENT]
    window._actions["edit-undo"].trigger()
    assert _layer_names(window.document) == ["Background"]


def test_put_layer_replaces_in_place_and_an_identical_call_records_nothing(
    window, host, events
):
    from daubed.core.document import save_flatten
    from daubed.render.buffers import pack_premultiplied
    from tests.display_oracle import assert_display_close

    compositor = window.canvas.compositor
    host.put_layer("fill", _fill(window))
    compositor.composite()
    new = _fill(window)
    new[1, 1] = 3
    assert host.put_layer("fill", new) == "replaced"
    compositor.composite()
    document = window.document
    shown = document.palette.lut_straight[save_flatten(document)]
    assert_display_close(compositor._buffer.array, pack_premultiplied(shown), 1)
    assert window.layers_panel.list.count() == 2
    steps = len(window.document.history.undo_items())
    del events[:]

    assert host.put_layer("fill", new.copy()) == "unchanged"

    assert len(window.document.history.undo_items()) == steps
    assert events == []
    window._actions["edit-undo"].trigger()
    assert (window.document.layers[1].pixels == PAINT_INDEX).all()


# Control: reverted by dropping the `render_entry` call in `addon_put_layer`;
# this goes red.
def test_put_layer_on_a_background_document_rerenders_its_thumbnail(
    window, host, events, tmp_path
):
    first = window.addon_active_uid()
    background = window.document
    _open(window, tmp_path, "second")
    active = window.document
    strip = window.document_strip
    strip.render_pending()
    key = strip._content._cache[first][0]
    del events[:]

    assert host.put_layer("fill", np.full((6, 8), 3, np.uint8), uid=first) == "added"

    assert _layer_names(background) == ["Background", "fill"]
    assert _layer_names(active) == ["Background"]
    assert events == []
    assert strip._content._cache[first][0] != key
    assert not background.history.is_clean


def test_put_layer_refuses_a_closed_uid(window, host, tmp_path):
    from daubed.hooks import LayerWriteRefused

    uid = _open(window, tmp_path)
    with pytest.raises(LayerWriteRefused) as caught:
        host.put_layer("fill", _fill(window), uid=uid + 1000)
    assert caught.value.reason == "closed"


# Control: reverted by dropping the busy guard in `addon_put_layer`; this goes red.
def test_put_layer_refuses_while_busy_or_mid_stroke(window, host, events, monkeypatch):
    from daubed.ui.addon_host import LayerWriteRefused

    with monkeypatch.context() as patch:
        patch.setattr(type(window), "is_busy", lambda self: True)
        with pytest.raises(LayerWriteRefused) as caught:
            host.put_layer("fill", _fill(window))
        assert caught.value.reason == "busy"

    window.canvas._stroking = True
    try:
        with pytest.raises(LayerWriteRefused) as caught:
            host.put_layer("fill", _fill(window))
    finally:
        window.canvas._stroking = False
    assert caught.value.reason == "busy"
    assert _layer_names(window.document) == ["Background"]
    assert not window.document.history.can_undo


def _hold_a_released_piece(window):
    """A Move piece lifted, dragged and released: live, with no stroke running."""
    from tests.test_editing_window import _select_region

    _select_region(window)
    window.select_tool("move")
    context = window.canvas.tool_context()
    tool = window.canvas.tool
    window.canvas._stroking = True
    tool.on_press(context, 3, 3)
    tool.on_move(context, 4, 3)
    window.canvas._stroking = False
    tool.on_release(context, 4, 3)
    assert window.canvas.tool_is_live


# Control: reverted by calling `put_layer_check` after `commit_tool()`; the
# refusal half goes red.
def test_put_layer_lands_a_floating_piece_first_and_a_refusal_leaves_it(
    window, host, events
):
    from daubed.ui.addon_host import LayerWriteRefused

    window.document.layers[0].locked = False
    host.put_layer("ref", _fill(window, 3))
    window.document.layers[1].locked = True
    window.document.active_index = 0
    _hold_a_released_piece(window)
    steps = len(window.document.history.undo_items())

    with pytest.raises(LayerWriteRefused) as caught:
        host.put_layer("ref", _fill(window, 0))
    assert caught.value.reason == "locked"
    assert window.canvas.tool_is_live
    assert len(window.document.history.undo_items()) == steps

    assert host.put_layer("fill", _fill(window)) == "added"
    assert not window.canvas.tool_is_live
    assert len(window.document.history.undo_items()) == steps + 2


def test_put_layer_from_inside_a_subscriber_is_a_dropped_programming_error(
    window, host, events
):
    calls = []

    def writes_back(event):
        calls.append(event)
        host.put_layer("fill", _fill(window))

    host.subscribe(writes_back)
    stroke(window, [(1, 1), (4, 1)])
    stroke(window, [(1, 3), (4, 3)])

    assert len(calls) == 1
    assert _layer_names(window.document) == ["Background"]
    assert window._addon_failures[0].startswith("probe (change subscriber): RuntimeError")


# ----------------------------------------------------------------------
# The Addons menu
# ----------------------------------------------------------------------


def _menu_titles(window) -> list[str]:
    return [action.text() for action in window.menuBar().actions()]


def test_the_addons_menu_appears_only_with_a_row(window, host):
    assert "A&ddons" not in _menu_titles(window)

    ran = []
    action = host.add_menu_action("tutor-next", "Next Lesson", "Go on.", lambda: ran.append(1))

    titles = _menu_titles(window)
    assert titles.index("A&ddons") == titles.index("&Help") - 1
    assert action.menuRole() == QAction.NoRole
    action.trigger()
    assert ran == [1]


def test_an_addon_row_is_in_the_keybind_editor(window, host):
    host.add_menu_action("tutor-next", "Next & Last", "Go on.", lambda: None)
    command_id = command_registry.addon_command_id("tutor-next")

    command = command_registry.by_id()[command_id]
    assert (command.label, command.default) == ("Next & Last", "")
    assert command_registry.section_of(command_id) == "Addons"
    assert window._actions[command_id].text() == "Next && Last"
    window.show_preferences()
    labels = window._settings_dialog._keybind_labels
    assert labels[command_id].text() == "Next & Last"
    for command in command_registry.commands():
        assert command.id in window._actions, f"{command.id} has no action"


def test_a_duplicate_row_name_is_refused(window, host):
    host.add_menu_action("same", "One", "One.", lambda: None)
    with pytest.raises(ValueError, match="already exists"):
        host.add_menu_action("same", "Two", "Two.", lambda: None)


@pytest.fixture
def stored_window(qapp, tmp_path, register_hook):
    """A window over a settings file holding `stored` keybinds, with its
    hooks run; returns `(window, host)`."""
    from daubed.ui.main_window import MainWindow
    from daubed.ui.settings import WindowSettings
    from tests.qt_teardown import dispose

    built = []

    def build(stored):
        settings = WindowSettings(QSettings(str(tmp_path / "daubED.ini"), QSettings.IniFormat))
        settings.keybinds = stored
        hosts = []
        register_hook(f"probe{len(built)}", hosts.append)
        window = MainWindow(settings=settings)
        built.append(window)
        window.run_addon_hooks()
        return window, hosts[0]

    yield build
    for window in built:
        window.close()
        dispose(qapp, window)


def test_a_stored_key_comes_back_on_the_addon_row(stored_window):
    command_id = command_registry.addon_command_id("tutor-next")
    window, host = stored_window({command_id: "Ctrl+Alt+J"})

    action = host.add_menu_action("tutor-next", "Next Lesson", "Go on.", lambda: None)

    assert action.shortcut() == QKeySequence("Ctrl+Alt+J")
    assert window._keybinds[command_id] == ("Ctrl+Alt+J", "")


def test_a_stored_key_that_clashes_is_left_off_and_said(stored_window):
    command_id = command_registry.addon_command_id("tutor-next")
    window, host = stored_window({command_id: "Ctrl+Z", "edit-undo": "Ctrl+Z"})

    action = host.add_menu_action("tutor-next", "Next Lesson", "Go on.", lambda: None)

    assert action.shortcut().isEmpty()
    assert window._keybinds[command_id] == ("", "")
    assert "left without its key Ctrl+Z" in window.status_message


def test_a_raising_menu_callback_is_reported(window, host):
    def broken():
        raise KeyError("lesson")

    action = host.add_menu_action("broken", "Broken", "Breaks.", broken)
    action.trigger()
    assert window._addon_failures == ["probe (menu broken): KeyError: 'lesson'"]


# ----------------------------------------------------------------------
# Rollback and leaks
# ----------------------------------------------------------------------


# Control: reverted by dropping WINDOW_HOOKS from `app.addon_registries`;
# this goes red.
def test_a_failing_addons_hooks_are_rolled_back(tmp_path, monkeypatch):
    root = tmp_path / "addons"
    root.mkdir()
    monkeypatch.setenv(addons.ENV_ADDON_PATH, str(root))
    monkeypatch.delenv(addons.ENV_NO_ADDONS, raising=False)
    (root / "half.py").write_text(
        "from daubed.hooks import WINDOW_HOOKS, WindowHook\n"
        "WINDOW_HOOKS.register(WindowHook('half', lambda host: None))\n"
        "raise RuntimeError('then broke')\n"
    )
    (root / "whole.py").write_text(
        "from daubed.hooks import WINDOW_HOOKS, WindowHook\n"
        "WINDOW_HOOKS.register(WindowHook('whole', lambda host: None))\n"
    )
    try:
        report = addons.load_addons(addon_registries(), ask=lambda path, digest: True)
        assert [record.name for record in report.failed] == ["half.py"]
        assert WINDOW_HOOKS.addon_names() == ("whole",)
    finally:
        WINDOW_HOOKS.reset_addons()
        addons.clear_last_report()
        for name in [n for n in sys.modules if n.startswith(addons.MODULE_PREFIX)]:
            del sys.modules[name]


# Control: reverted by dropping WINDOW_HOOKS from `no_leaked_addons`; this
# goes red.
def test_a_leaked_hook_fails_the_autouse_check():
    from tests.conftest import no_leaked_addons

    check = no_leaked_addons.__wrapped__()
    next(check)
    WINDOW_HOOKS.register(WindowHook("leaky", lambda host: None))
    with pytest.raises(pytest.fail.Exception, match="WINDOW_HOOKS: leaky"):
        next(check)
    assert WINDOW_HOOKS.addon_names() == ()
