"""The perf trace's op hooks in the window: effects, their dialogs, undo,
open, save, and the post-stroke work on a drag's line.

Times come from a fake clock installed as `perf_trace._now`, which nothing
but a patched prompt advances, so a prompt's time showing up in an op's
total is the only way that total can leave 0 ms.
"""

from __future__ import annotations

import os

import numpy as np
import pytest
from PyQt5.QtCore import QEvent, QPointF, Qt
from PyQt5.QtGui import QMouseEvent
from PyQt5.QtWidgets import QDialog

from daubed import perf_trace
from daubed.core.document import Document
from daubed.core.geometry import Size
from daubed.core.layer import Layer, PixelKind
from daubed.io import atomic, png_doc
from daubed.ui import main_window as main_window_module

PROMPT_MS = 50


class _Clock:
    def __init__(self) -> None:
        self.t = 100.0

    def now(self) -> float:
        return self.t

    def advance(self, ms: float) -> None:
        self.t += ms / 1000


@pytest.fixture(autouse=True)
def quiet_trace(monkeypatch):
    perf_trace.reset()
    monkeypatch.setattr(perf_trace, "_idle_scheduler", None)
    monkeypatch.setattr(perf_trace, "_platform_text", lambda: "")
    yield
    perf_trace.enable(False)


@pytest.fixture
def clock(monkeypatch):
    fake = _Clock()
    monkeypatch.setattr(perf_trace, "_now", fake.now)
    return fake


def _rgba_document() -> Document:
    pixels = np.zeros((24, 32, 4), dtype=np.uint8)
    pixels[..., 0] = np.arange(32, dtype=np.uint8) * 8
    pixels[..., 3] = 255
    return Document(
        size=Size(32, 24), kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels, name="Layer 1")]
    )


@pytest.fixture
def sample_png(tmp_path):
    path = tmp_path / "sample.png"
    png_doc.save(_rgba_document(), path)
    return path


@pytest.fixture
def opened(window, sample_png):
    """The window with `sample_png` open, recording only from here on."""
    assert window.load_path(sample_png)
    perf_trace.enable(True)
    return window


def _op_line(label: str) -> str:
    perf_trace.flush_pending_op()
    lines = [text for _stamp, text in perf_trace.entries()
             if text.startswith(f"perf op {label}:")]
    assert len(lines) == 1, perf_trace.text()
    return lines[0]


def _phases(line: str) -> set[str]:
    """The phase names of a `perf op` line's second field."""
    words = line.split(" | ")[1].split()
    return set(words[0::2])


def test_an_applied_operation_writes_its_op_with_run_and_refresh(opened, clock):
    assert opened._apply_operation("invert", {})

    line = _op_line("apply-invert")
    assert {"run", "refresh"} <= _phases(line)


def test_an_operation_keys_underscores_print_as_hyphens(opened, clock):
    assert opened._apply_operation("black_and_white", {})

    assert {"run", "refresh"} <= _phases(_op_line("apply-black-and-white"))


def test_an_operation_dialog_is_an_op_that_excludes_its_exec(opened, clock, monkeypatch):
    real = opened.operation_dialog

    def opening(*args, **kwargs):
        dialog = real(*args, **kwargs)

        def exec_():
            clock.advance(PROMPT_MS)
            return QDialog.Rejected

        dialog.exec_ = exec_
        return dialog

    monkeypatch.setattr(opened, "operation_dialog", opening)
    opened._run_operation("noise")

    line = _op_line("dialog-noise")
    assert line.startswith("perf op dialog-noise: 0ms"), line


def test_undo_writes_its_op_with_history_and_refresh(opened, clock):
    assert opened._apply_operation("invert", {})
    opened.undo()

    line = _op_line("undo")
    assert {"history", "refresh"} <= _phases(line)


def test_a_history_jump_is_one_op_whose_undos_add_to_its_phases(opened, clock):
    assert opened._apply_operation("invert", {})
    assert opened._apply_operation("invert", {})
    perf_trace.flush_pending_op()
    opened.rewind_to(0)

    # The undos are not nested ops, so their phases are the jump's own, counted once.
    line = _op_line("history-jump")
    phases = _phases(line)
    assert {"history", "refresh"} <= phases, line
    assert not any(name.startswith("undo") for name in phases), line


def test_a_png_save_is_an_op_split_into_encode_write_and_replace(
    opened, clock, tmp_path, monkeypatch
):
    target = tmp_path / "saved.png"

    def ask(*_args, **_kwargs):
        clock.advance(PROMPT_MS)
        return str(target), ""

    monkeypatch.setattr(main_window_module, "ask_save_image_path", ask)
    assert opened.save_file_as()
    assert target.exists()

    line = _op_line("save")
    assert line.startswith("perf op save: 0ms"), line
    assert {"flatten", "encode", "write", "fsync", "replace"} <= _phases(line)


def test_a_retried_replace_counts_its_retries_on_the_save_line(tmp_path, clock, monkeypatch):
    real_replace = os.replace
    refusals = [PermissionError("held by a scanner")]

    def replace(src, dst):
        if refusals:
            raise refusals.pop()
        real_replace(src, dst)

    monkeypatch.setattr(atomic, "_REPLACE_RETRIES", 1)
    monkeypatch.setattr(atomic, "_REPLACE_BACKOFF", 0.0)
    monkeypatch.setattr(os, "replace", replace)
    perf_trace.enable(True)
    with perf_trace.op("save"):
        atomic.write_bytes(tmp_path / "out.bin", b"data")

    assert (tmp_path / "out.bin").read_bytes() == b"data"
    line = _op_line("save")
    assert "replace" in _phases(line)
    assert " | retries 1" in line, line


def test_a_save_without_a_retry_prints_no_retries(tmp_path, clock):
    perf_trace.enable(True)
    with perf_trace.op("save"):
        atomic.write_bytes(tmp_path / "out.bin", b"data")

    assert "retries" not in _op_line("save")


class _SaveDied(Exception):
    pass


def _assert_failed_save_left_everything(path, raised, error) -> None:
    """The caller's own exception, the old bytes, no temp file, nothing open."""
    assert raised.value is error
    assert path.read_bytes() == b"original"
    assert [entry.name for entry in path.parent.iterdir()] == [path.name]
    assert perf_trace._open_phases == [] and perf_trace._op_stack == []


def test_a_save_that_raises_while_recording_leaves_the_file_and_the_trace_whole(
    tmp_path, clock
):
    path = tmp_path / "out.bin"
    path.write_bytes(b"original")
    error = _SaveDied("the encoder died")
    perf_trace.enable(True)
    with pytest.raises(_SaveDied) as raised, perf_trace.op("save"):
        with atomic.writing(path) as fh:
            fh.write(b"partial")
            raise error
    _assert_failed_save_left_everything(path, raised, error)


@pytest.mark.parametrize("retries", [0, 2])
def test_a_replace_refused_past_its_retries_while_recording_leaves_everything_whole(
    tmp_path, clock, monkeypatch, retries
):
    path = tmp_path / "out.bin"
    path.write_bytes(b"original")
    error = PermissionError("held by a scanner")

    def replace(src, dst):
        raise error

    monkeypatch.setattr(atomic, "_REPLACE_RETRIES", retries)
    monkeypatch.setattr(atomic, "_REPLACE_BACKOFF", 0.0)
    monkeypatch.setattr(os, "replace", replace)
    perf_trace.enable(True)
    with pytest.raises(PermissionError) as raised, perf_trace.op("save"):
        atomic.write_bytes(path, b"data")
    _assert_failed_save_left_everything(path, raised, error)


def test_open_is_an_op_with_a_load_phase_that_excludes_its_prompt(
    window, sample_png, clock, monkeypatch
):
    def ask(path, *, ask):
        clock.advance(PROMPT_MS)
        return {}

    monkeypatch.setattr(window, "_load_options_for", ask)
    perf_trace.enable(True)
    assert window.load_path(sample_png)

    line = _op_line("open")
    assert line.startswith("perf op open: 0ms"), line
    assert {"load", "build"} <= _phases(line)
    assert " | PNG image 32x24" in line, line


# ----------------------------------------------------------------------
# the window's post-stroke work lands on the drag's line
# ----------------------------------------------------------------------


def _send(canvas, kind, x: float, button=Qt.NoButton, buttons=Qt.NoButton) -> None:
    pos = canvas.mapFromScene(QPointF(x + 0.5, 10.5))
    event = QMouseEvent(kind, QPointF(pos), button, buttons, Qt.NoModifier)
    {
        QEvent.MouseButtonPress: canvas.mousePressEvent,
        QEvent.MouseMove: canvas.mouseMoveEvent,
        QEvent.MouseButtonRelease: canvas.mouseReleaseEvent,
    }[kind](event)


def _press_and_move(canvas, moves: int = 3) -> None:
    _send(canvas, QEvent.MouseButtonPress, 4, Qt.LeftButton, Qt.LeftButton)
    for step in range(1, moves + 1):
        _send(canvas, QEvent.MouseMove, 4 + 2 * step, buttons=Qt.LeftButton)


def _drag_entry() -> str:
    drags = [text for _stamp, text in perf_trace.entries() if text.startswith("perf drag")]
    assert len(drags) == 1, perf_trace.text()
    return drags[0]


def _end_line(entry: str) -> str:
    ends = [line for line in entry.splitlines() if line.strip().startswith("| end:")]
    assert len(ends) == 1, entry
    return ends[0]


@pytest.mark.parametrize("ending", ["release", "escape"])
def test_the_windows_after_stroke_work_is_on_the_drag_line(window, sample_png, ending):
    assert window.load_path(sample_png)
    window.select_tool("brush")
    perf_trace.enable(True)
    _press_and_move(window.canvas)
    if ending == "release":
        _send(window.canvas, QEvent.MouseButtonRelease, 10, Qt.LeftButton)
    else:
        assert window.canvas.cancel_on_escape()

    assert "after-stroke" in _end_line(_drag_entry())
