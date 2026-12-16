"""Help > Perf Trace: the dialog, the event-loop timers and the launch switch.

The recorder itself is `tests/test_perf_trace.py`'s; this file covers what
the Qt side adds to it: the Record box turning recording, both timers and
the gc hook on and off, the `perf env` line each start writes, the live
view, and the buttons.
"""

from __future__ import annotations

import gc
from collections import deque

import pytest
from PyQt5.QtCore import Qt
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication

from daubed import perf_trace
from daubed.ui import perf_trace_dialog, perf_watch


@pytest.fixture
def trace(window, monkeypatch):
    """The dialog's window, with Defender's probe stubbed (on Windows the
    real one runs PowerShell) and everything turned off again at the end."""
    monkeypatch.setattr(perf_watch, "_defender_probe", lambda: "stubbed")
    yield window
    _join_probe()
    perf_watch.end()


def _join_probe() -> None:
    if perf_watch._probe_thread is not None:
        perf_watch._probe_thread.join(10)


def _texts() -> list[str]:
    return [text for _stamp, text in perf_trace.entries()]


def _dialog(window) -> perf_trace_dialog.PerfTraceDialog:
    dialog = window.show_perf_trace()
    QApplication.processEvents()
    return dialog


def test_the_menu_entry_opens_one_kept_dialog(trace):
    action = trace._actions["help-perf-trace"]
    assert action.text() == "Perf &Trace..."
    assert action.statusTip() == (
        "Time strokes, effects, repaints and freezes, to find what makes "
        "the program slow on this machine."
    )
    action.trigger()
    first = trace._perf_trace_dialog
    assert first.isVisible()
    assert not first.isModal()
    first.close()
    assert trace.show_perf_trace() is first


def test_record_toggles_the_recorder_both_timers_and_the_gc_hook(trace):
    dialog = _dialog(trace)
    assert not perf_trace.is_enabled()
    assert not perf_watch.is_running()
    assert not dialog.marker.isEnabled()
    assert dialog.status.text() == "Off, 0 entries"

    dialog.record.setChecked(True)
    assert perf_trace.is_enabled()
    assert perf_watch.is_running()
    assert perf_trace._on_gc in gc.callbacks
    assert perf_trace._idle_scheduler is perf_watch._restart_quiet
    perf_trace._idle_scheduler()
    assert perf_watch.quiet_pending()
    assert dialog.marker.isEnabled() and dialog.add_marker_button.isEnabled()
    assert dialog.status.text().startswith("On since ")

    dialog.record.setChecked(False)
    assert not perf_trace.is_enabled()
    assert not perf_watch.is_running()
    assert not perf_watch.quiet_pending()
    assert perf_trace._on_gc not in gc.callbacks
    assert perf_trace._idle_scheduler is None
    assert not dialog.marker.isEnabled()


def test_closing_the_window_keeps_recording(trace):
    dialog = _dialog(trace)
    dialog.record.setChecked(True)
    dialog.close()
    assert perf_trace.is_enabled() and perf_watch.is_running()
    assert trace.show_perf_trace().record.isChecked()


def test_each_start_writes_the_env_line_and_defender_follows_from_a_thread(trace):
    dialog = _dialog(trace)
    dialog.record.setChecked(True)
    first = _texts()[0]
    assert first.startswith("perf env: os ")
    for key in ("numpy", "pool_render", "qt_platform", "window", "canvas_viewport"):
        assert f", {key} " in first
    assert "defender_realtime" not in first

    _join_probe()
    perf_watch._beat()
    assert "perf env: defender_realtime stubbed" in _texts()

    dialog.record.setChecked(False)
    dialog.record.setChecked(True)
    assert sum(text.startswith("perf env: os ") for text in _texts()) == 2


def test_a_recorded_entry_appears_in_the_view(trace):
    dialog = _dialog(trace)
    dialog.record.setChecked(True)
    perf_trace.mark("while the dialog is open")
    assert "perf mark: while the dialog is open" in dialog.view.toPlainText()
    assert dialog.status.text().endswith(f", {len(perf_trace.entries())} entries")


def test_the_view_drops_what_the_ring_evicts(trace, monkeypatch):
    """Multi-line entries included, the view holds exactly the ring."""
    monkeypatch.setattr(perf_trace, "_ring", deque(maxlen=5))
    dialog = _dialog(trace)
    dialog.record.setChecked(True)
    for index in range(12):
        perf_trace._write(f"entry {index}\n  | part {index}" if index % 3 else f"entry {index}")
    assert perf_trace.count_entries() == 5
    assert dialog.view.toPlainText() == perf_trace.text()
    assert dialog.status.text().endswith(", 5 entries")
    assert not dialog.view.isUndoRedoEnabled()


def test_the_view_follows_the_bottom_unless_scrolled_up(trace):
    dialog = _dialog(trace)
    dialog.record.setChecked(True)
    for index in range(200):
        perf_trace.mark(f"line {index}")
    bar = dialog.view.verticalScrollBar()
    assert bar.maximum() > 0
    assert bar.value() == bar.maximum()
    bar.setValue(0)
    perf_trace.mark("one more")
    assert bar.value() == 0


def test_add_marker_writes_a_mark_and_empty_text_adds_nothing(trace):
    dialog = _dialog(trace)
    dialog.record.setChecked(True)
    def marks() -> list[str]:
        return [text for text in _texts() if text.startswith("perf mark")]

    dialog.marker.setText("   ")
    dialog.add_marker_button.click()
    assert marks() == []

    dialog.marker.setText("opened the big file")
    dialog.add_marker_button.click()
    assert marks() == ["perf mark: opened the big file"]
    assert dialog.marker.text() == ""

    dialog.marker.setText("pressed enter")
    QTest.keyClick(dialog.marker, Qt.Key_Return)
    assert marks()[-1] == "perf mark: pressed enter"
    # Enter in the field is not also the dialog's default button.
    assert dialog.isVisible()


def test_clear_empties_the_ring_and_the_view(trace):
    dialog = _dialog(trace)
    dialog.record.setChecked(True)
    perf_trace.mark("gone soon")
    dialog.clear_button.click()
    assert perf_trace.entries() == []
    assert dialog.view.toPlainText() == ""
    assert dialog.status.text().endswith(", 0 entries")


def test_save_as_writes_the_whole_trace_with_the_pending_op(trace, tmp_path, monkeypatch):
    dialog = _dialog(trace)
    dialog.record.setChecked(True)
    with perf_trace.op("zoom"):
        pass
    target = tmp_path / "trace.txt"
    asked = []

    def choose(parent, caption, directory, filters):
        asked.append(directory)
        return str(target), ""

    monkeypatch.setattr(perf_trace_dialog.QFileDialog, "getSaveFileName", choose)
    assert dialog.save_as() == str(target)
    assert asked == ["daubED-perf-trace.txt"]
    written = target.read_text(encoding="utf-8")
    assert written == perf_trace.text() + "\n"
    assert "perf op zoom" in written


def test_save_as_cancelled_writes_nothing(trace, tmp_path, monkeypatch):
    dialog = _dialog(trace)
    monkeypatch.setattr(
        perf_trace_dialog.QFileDialog, "getSaveFileName", lambda *a: ("", "")
    )
    assert dialog.save_as() == ""
    assert list(tmp_path.iterdir()) == []


def test_copy_all_puts_the_trace_on_the_clipboard(trace):
    dialog = _dialog(trace)
    dialog.record.setChecked(True)
    perf_trace.mark("to paste")
    QApplication.clipboard().clear()
    dialog.copy_button.click()
    assert QApplication.clipboard().text() == perf_trace.text()
    assert "perf mark: to paste" in QApplication.clipboard().text()


# --- the heartbeat ------------------------------------------------------------


class _Clock:
    def __init__(self) -> None:
        self.t = 100.0

    def now(self) -> float:
        return self.t


def test_a_late_beat_is_a_stall_and_the_first_beat_after_a_restart_is_not(
    trace, monkeypatch
):
    clock = _Clock()
    monkeypatch.setattr(perf_trace, "_now", clock.now)
    dialog = _dialog(trace)

    def stalls() -> list[str]:
        return [text for text in _texts() if text.startswith("perf stall")]

    dialog.record.setChecked(True)
    clock.t += perf_watch.HEARTBEAT_MS / 1000
    perf_watch._beat()
    dialog.record.setChecked(False)
    # Off for half a minute: the restart must seed, not measure from the last beat.
    clock.t += 30.0
    dialog.record.setChecked(True)
    clock.t += perf_watch.HEARTBEAT_MS / 1000
    perf_watch._beat()
    assert stalls() == []

    clock.t += (perf_watch.HEARTBEAT_MS + 300) / 1000
    perf_watch._beat()
    assert len(stalls()) == 1
    assert stalls()[0].startswith("perf stall 300ms (")
    assert "gui cpu " in stalls()[0] and "process cpu " in stalls()[0]


def test_the_quiet_timer_and_unticking_record_each_write_the_pending_op(trace, monkeypatch):
    clock = _Clock()
    monkeypatch.setattr(perf_trace, "_now", clock.now)
    dialog = _dialog(trace)
    dialog.record.setChecked(True)

    def ops() -> list[str]:
        return [text for text in _texts() if text.startswith("perf op")]

    with perf_trace.op("zoom"):
        clock.t += 0.01
    assert ops() == []
    assert perf_watch.quiet_pending()
    clock.t += perf_trace.ARM_EXPIRY_S
    perf_watch._quiet.timeout.emit()
    assert [text.split(":")[0] for text in ops()] == ["perf op zoom"]

    with perf_trace.op("undo"):
        clock.t += 0.01
    dialog.record.setChecked(False)
    assert [text.split(":")[0] for text in ops()] == ["perf op zoom", "perf op undo"]


# --- the launch switch --------------------------------------------------------

#: `tests/test_app.py`'s batch harness, reporting the recorder's state once
#: the window is up instead of what it opened.
LAUNCH_SOURCE_REPORT = (
    "from daubed import perf_trace\n"
    "    from daubed.ui import perf_watch\n"
    "    import gc\n"
    '    print(f"recording: {perf_trace.is_enabled()}", flush=True)\n'
    '    print(f"heartbeat: {perf_watch.is_running()}", flush=True)\n'
    '    print(f"gc hook: {perf_trace._on_gc in gc.callbacks}", flush=True)\n'
    '    first = perf_trace.entries()[0][1] if perf_trace.entries() else ""\n'
    '    print(f"first: {first[:40]}", flush=True)\n'
    "    perf_watch.end()\n"
)


@pytest.mark.parametrize("value", ["1", ""])
def test_the_environment_switch_starts_recording_at_launch(tmp_path, value):
    from tests.test_app import BATCH_OPEN_SOURCE, _run_batch_open

    marker = 'print(f"windows: {len(windows)}", flush=True)'
    assert marker in BATCH_OPEN_SOURCE
    source = BATCH_OPEN_SOURCE.replace(marker, LAUNCH_SOURCE_REPORT + "    " + marker)
    lines = _run_batch_open(tmp_path, extra_env={"DAUBED_PERF_TRACE": value}, source=source)
    on = value == "1"
    assert f"recording: {on}" in lines
    assert f"heartbeat: {on}" in lines
    assert f"gc hook: {on}" in lines
    first = next(line for line in lines if line.startswith("first:"))
    assert first.startswith("first: perf env: os ") == on
