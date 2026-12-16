"""The Qt side of Perf Trace: what drives the recorder from the event loop.

`daubed.perf_trace` records and formats; it has no timers, since it is
Qt-free. Two live here, and both run only while recording:

- **The heartbeat**, a `HEARTBEAT_MS` precise timer. A beat that arrives
  more than `STALL_THRESHOLD_MS` late means the event loop was held that
  long, and goes to `perf_trace.stall()` with the GUI thread's and the
  process's CPU time over the gap since the previous beat (so it includes
  the beat interval itself), which is what tells our own work from a wait.
  Every beat also drains what worker threads queued, so a background
  `perf env` shows without waiting for the next repaint.
- **The quiet timer**, installed as the recorder's idle scheduler: restarted
  on every repaint and op recorded outside a drag, it writes the pending op
  and view lines `QUIET_MS` after the last one. The recorder writes a view
  line that has covered its own cap without it, since the marching ants
  repaint for as long as a selection exists and quiet may never come.

`begin(window)` and `end()` turn recording on and off with everything that
goes with it (the timers, the gc hook, the `perf env` line), for the dialog's
Record box and for `DAUBED_PERF_TRACE=1` at launch.
"""

from __future__ import annotations

import threading
import time
from datetime import datetime

from PyQt5.QtCore import QCoreApplication, Qt, QTimer

from daubed import perf_trace

HEARTBEAT_MS = 50
STALL_THRESHOLD_MS = 150
QUIET_MS = 500

_heartbeat: QTimer | None = None
_quiet: QTimer | None = None
# The previous beat: wall clock (perf_trace's), GUI thread CPU, process CPU.
_last = (0.0, 0.0, 0.0)
_since: datetime | None = None
_probe_thread: threading.Thread | None = None


def _defender_probe() -> str:
    from daubed.perf_bench import defender_realtime

    return defender_realtime()


def _sample() -> tuple[float, float, float]:
    return perf_trace._now(), time.thread_time(), time.process_time()


def _beat() -> None:
    global _last
    if not perf_trace.is_enabled():
        return
    current = _sample()
    late_ms = (current[0] - _last[0]) * 1000 - HEARTBEAT_MS
    gui_cpu_ms = (current[1] - _last[1]) * 1000
    process_cpu_ms = (current[2] - _last[2]) * 1000
    _last = current
    perf_trace.drain()
    if late_ms > STALL_THRESHOLD_MS:
        perf_trace.stall(late_ms, gui_cpu_ms, process_cpu_ms)


def _restart_quiet() -> None:
    if _quiet is not None:
        _quiet.start()


def _on_quiet() -> None:
    perf_trace.flush_idle()


def _make_timers() -> None:
    global _heartbeat, _quiet
    if _heartbeat is not None:
        return
    _heartbeat = QTimer()
    _heartbeat.setTimerType(Qt.PreciseTimer)
    _heartbeat.setInterval(HEARTBEAT_MS)
    _heartbeat.timeout.connect(_beat)
    _quiet = QTimer()
    _quiet.setSingleShot(True)
    _quiet.setInterval(QUIET_MS)
    _quiet.timeout.connect(_on_quiet)


def start() -> None:
    """Starts the heartbeat and installs the quiet timer. Seeds the heartbeat
    here, so the first beat after a start is not read as a stall."""
    global _last
    if QCoreApplication.instance() is None:
        return
    _make_timers()
    _last = _sample()
    _heartbeat.start()
    perf_trace.set_idle_scheduler(_restart_quiet)


def stop() -> None:
    if _heartbeat is not None:
        _heartbeat.stop()
        _quiet.stop()
    perf_trace.set_idle_scheduler(None)


def is_running() -> bool:
    return _heartbeat is not None and _heartbeat.isActive()


def quiet_pending() -> bool:
    """Whether the quiet timer is counting down to a flush."""
    return _quiet is not None and _quiet.isActive()


def since() -> datetime | None:
    """When `begin()` last turned recording on, or None while off."""
    return _since if perf_trace.is_enabled() else None


def env_pairs(window) -> list[tuple[str, object]]:
    """The bench's environment keys, then the window's size and the canvas
    viewport's size in device pixels."""
    from PyQt5.QtWidgets import QApplication

    from daubed.perf_bench import environment_pairs

    pairs = environment_pairs(QApplication.instance())
    pairs.append(("window", f"{window.width()}x{window.height()}"))
    viewport = window.canvas.viewport()
    ratio = viewport.devicePixelRatioF()
    pairs.append((
        "canvas_viewport",
        f"{round(viewport.width() * ratio)}x{round(viewport.height() * ratio)}",
    ))
    return pairs


def _probe_defender() -> None:
    try:
        answer = _defender_probe()
    except Exception as exc:  # noqa: BLE001, an environment line is never fatal
        answer = f"unknown ({type(exc).__name__})"
    perf_trace.env([("defender_realtime", answer)])


def begin(window) -> None:
    """Turns recording on: the recorder, the gc hook, both timers, and a
    `perf env` line, with Defender's state following from a daemon thread."""
    global _since, _probe_thread
    perf_trace.enable(True)
    perf_trace.set_gc_hook(True)
    start()
    _since = datetime.now()
    perf_trace.env(env_pairs(window))
    _probe_thread = threading.Thread(
        target=_probe_defender, name="daubed-perf-env", daemon=True
    )
    _probe_thread.start()


def end() -> None:
    """Turns recording off, writing what is pending first (the recorder
    neither flushes nor clears on its own when switched off)."""
    global _since
    perf_trace.flush_idle(force=True)
    stop()
    perf_trace.set_gc_hook(False)
    perf_trace.enable(False)
    _since = None
