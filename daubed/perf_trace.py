"""Perf Trace: where the time goes in what the user actually did.

`perf_bench` times fixed cells in isolation; this times the session in front
of it. Recording is off unless Help > Perf Trace turns it on, or
`DAUBED_PERF_TRACE=1` turns it on at import so a load at startup is traced.
`DAUBED_PERF_TRACE_FILE=<path>` also appends each entry to that file as it is
recorded (opened once, flushed per entry), for a freeze or a crash where the
dialog cannot be reached. A failed open or write records one
`perf trace: file mirror off (<reason>)` entry and stops mirroring; it never
raises. The mirror is a log rather than a document, so it is appended to in
place; saving the text from the dialog goes through the atomic writer.

Qt-free and importing nothing from `daubed` but `perf_trace_lines` (the
per-line aggregates and their text, equally Qt-free), so any layer can call
it, `core/` included. The timers that drive it from the event loop live on
the Qt side.

**The lines.** Entries go to their own ring of `RING_MAX_ENTRIES`, never the
Session Log (a traced drag session writes several lines a second, and would
evict the startup lines a crash report is built from). Each entry is
prefixed `[HH:MM:SS]`; a multi-line entry is one entry.

- `perf env: key value, ...` when recording starts. A probe that takes
  seconds arrives later as a second `perf env` entry from its own thread.
- `perf drag <tool>: N steps, Xms total, Yms/step (max M), wall W, untimed U,
  brush <size shape>, platform P, S steps/repaint`, then indented `|` lines:
  the phases per step, `end:` for phases after the last step (the release),
  the repaints, composites, pool runs, `input: moves M` and gc. A step is one
  mouse move or one tool timer tick that reached the tool; a click that
  never moved is a one-step drag. `wall` is the handlers' own wall time
  (`span()`), and `untimed` is that minus the phases recorded inside them.
- `perf op <label>[ xN]: Xms | phases untimed U | then paint P | extras` for a
  one-shot action. Consecutive ops with the same label merge into one `xN`
  line (total, mean, max), written when a different op starts, a drag
  begins, the idle flush runs or the dialog reads. An op opened inside a drag
  or inside another op is only a phase of it, and the phases it opens print
  as its sub-phases (`undo.history`), so the outer line counts its time once;
  one with the open op's own label adds nothing. A known limit: a Ctrl+Z
  that cancels a stroke opens `undo` inside the drag and ends the drag
  before it closes, so it writes no `perf op undo` line of its own.
- `then paint`: every top-level op arms the next canvas repaint, and that
  repaint's time, its split and the composites and pool runs inside it print
  on the op's line, since a felt apply or undo is the op plus the paint that
  shows it. The arm expires after `ARM_EXPIRY_S`, or at the next op or drag,
  and then prints `then paint none`, so an op that scheduled no paint does
  not hand its blame to whatever repaints next.
- `perf preview <key>: R requests, S superseded, C cancelled, build B mean
  (max), shown L mean after request (max), gui G mean, join on close J` for
  one effect dialog's preview session, written when the preview is removed.
  `shown` runs from the oldest request the display had not yet answered to
  the paint that showed a result, which is the lag a slider drag feels.
  `superseded` is requests that never reported a build (replaced before
  they started). Requests come from paint, so scrolling or zooming under an
  open dialog counts as requests too. A document switch under a dialog that
  opens a new image (`opens_new_image`) ends the session, so its preview
  prints as a `perf preview preview` line and then a line under its own name.
- `perf view: repaint ..., viewport paint ..., composite ..., cause ants N,
  edit N, ...` for repaints outside any drag or op. It is written once the
  canvas has been quiet a moment (the idle scheduler) or once a line has
  covered `VIEW_CAP_S`, whichever comes first: the marching ants repaint
  several times a second for as long as a selection exists, so quiet may
  never come. Each repaint is counted under the first cause set since the
  previous one (`repaint_cause()`), since that is the request that
  scheduled it; one with none set counts as `other`.
- `perf stall Xms (cause; gc; gui cpu A of X, process cpu B; covered C of X:
  top 3)`: the event-loop heartbeat fired X late. The cause is the op,
  phase or span that covered at least half of it (`in op <label>: <phase>`,
  `in <phase>`), else `untimed, during a drag` or `untimed, last op <label>
  N ms ago`. The CPU split says what kind of wait it was: GUI CPU near X is
  our own Python or numpy work, low GUI CPU with high process CPU is the GIL
  or a pool holding it, both low is waiting (disk, an antivirus scan,
  paging, a VM descheduled). On Windows `time.thread_time` ticks at about
  15.6 ms, which is fine against a stall threshold ten times that.
  `covered` is the union of the timed entries inside the window, so a gc
  inside a phase counts once; the entries are a bounded buffer (sub-phases
  stay out of it, since their parent covers them), and a window that
  outlasts it prints `covered >= C`.
- `perf mark: <text>`, the dialog's marker, so whoever records can say what
  they were doing.

**Phases.** `phase()` times a named part of the open step or op.
`sub_phase(parent, name)` splits an open phase without counting it twice: it
prints as `parent.name` beside the parent and stays out of every sum.
`inner_phase(name)` is either, whichever the moment wants: a sub-phase of
the innermost open phase, else a phase of its own. `repaint_phase()`
splits a repaint, printed in brackets after the repaint total with `other`
for the rest; one opened inside another prints as
`outer.inner`, and only the outermost count toward `other`.

**Pools.** `pool_timer(name, workers)` brackets one run of a band or tile
pool: its `wrap()` and `submitter()` time each band on its worker, and on exit
it reports once through `pool_run()` as `pool <name>: R runs, B bands, busy
P%, wait W max`. `busy` is the bands' summed time over wall x workers, `wait`
the longest any band waited from its own submit to its start (so a pool fed
one band at a time still reads true), and the caller's per-band callback
(`on_done()`, a progress report) prints apart as `on_done`, outside `busy`.
A run with one band or one worker prints `inline`. The band's own exception
passes through the timing untouched.

**Zero cost when off.** Near enough: every hook starts with a check of one
module bool, so off it costs a call and that check; a context-manager hook
then returns the one shared `_NULL`, allocating nothing, and its enter and
exit are two more trivial calls. No hook belongs inside a
per-pixel or per-band numpy loop; a pool chooses its timed path once per
run, never per band.

**The GUI thread only, except four sinks.** The phase, op, span, drag,
repaint, preview and marker hooks are no-ops on any thread but the main one
(checked only while recording), which is what keeps a preview build's work on
the preview thread from corrupting the GUI's phase stack. Worker threads
report through `pool_run()`, `preview_built()`, `env()` and the gc callback,
each of which only appends to one queue that the GUI thread drains. A pool
run reported from another thread lands on the open preview session's line if
there is one, else on the next line the GUI thread writes.

**Time** is read only through `_now()`, in seconds, so tests drive a fake
clock and a pool wrapper can time its bands on the same clock.
"""

from __future__ import annotations

import gc
import os
import sys
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable
from contextlib import nullcontext
from datetime import datetime
from functools import partial
from typing import Self

from daubed.perf_trace_lines import (
    Arm,
    Extras,
    GcAgg,
    PaintAgg,
    PendingOp,
    PreviewSession,
    covered_text,
)

RING_MAX_ENTRIES = 4000
# The heartbeat's stall threshold is 150 ms; a gen-0/1 collection this long reaches the window.
YOUNG_GC_MIN_MS = 5.0
ARM_EXPIRY_S = 1.0
VIEW_CAP_S = 5.0
# Entries a stall's window can see. Count-bounded; a long window can outlast it.
_RECENT_MAXLEN = 512
# Detail prefix of a span's _recent entry: in a stall's cause, never its covered sum.
_SPAN = "span "

_enabled = os.environ.get("DAUBED_PERF_TRACE") == "1"
_NULL = nullcontext()
# The main thread is the one the GUI runs on.
_GUI_IDENT = threading.main_thread().ident
_idle_scheduler: Callable[[], None] | None = None


def _now() -> float:
    return time.perf_counter()


def now() -> float:
    """The trace's clock, in seconds, for a caller timing something it reports."""
    return _now()


def _on_gui() -> bool:
    return threading.get_ident() == _GUI_IDENT


def enable(on: bool) -> None:
    """Turns recording on or off. A switch drops every half-recorded thing (an
    open drag, op, arm or preview session), since its end may arrive while off
    and would never be seen; the written ring, listeners and mirror stay."""
    global _enabled
    if on != _enabled:
        # Worker env lines are whole lines already recorded; anything else queued is half of one.
        # list() first: copied in one C call, so a worker's append cannot land mid-iteration.
        queued_env = [item for item in list(_raw) if item[0] == "env"]
        globals().update({
            name: value for name, value in _fresh_state().items() if name not in _KEPT_ON_SWITCH
        })
        _raw.extend(queued_env)
    _enabled = on


def is_enabled() -> bool:
    return _enabled


def set_idle_scheduler(scheduler: Callable[[], None] | None) -> None:
    """Called on every repaint and op recorded outside a drag; the Qt side
    installs a restart of its quiet timer, which ends in `flush_idle()`."""
    global _idle_scheduler
    _idle_scheduler = scheduler


# ----------------------------------------------------------------------
# recorded state (every name here is in _fresh_state())
# ----------------------------------------------------------------------

# The ring of written entries, (wall time, text).
_ring: deque[tuple[datetime, str]] = deque(maxlen=RING_MAX_ENTRIES)
_listeners: list[Callable[[str], None]] = []
_mirror_path: str | None = os.environ.get("DAUBED_PERF_TRACE_FILE") or None
_mirror_file = None
# Appended on any thread, drained on the GUI thread (_drain()).
_raw: deque = deque()

# The open step's phase ms, closed steps' totals, and per-phase sums over the drag.
_current_step: dict[str, float] = {}
_step_totals: list[float] = []
_phase_sums: dict[str, float] = {}
_phase_order: list[str] = []
# Names of phase()s open, outermost first, for sub_phase()'s parent check.
_open_phases: list[str] = []
# Every sub_phase() name seen: printed like a phase, left out of every sum.
_SUB_PHASES: set[str] = set()

# Repaints and extras owed to the next drag or view line.
_paint = PaintAgg()
_pending_extras = Extras()
# While a repaint is open: where its time, phases and composites go.
_paint_target: PaintAgg | None = None
_paint_extras: Extras | None = None
_repaint_depth = 0
_repaint_stack: list[str] = []
_viewport_depth = 0
# The cause the next repaint is counted under.
_cause: str | None = None
# When the first event owed to the next view line arrived (VIEW_CAP_S).
_view_since: float | None = None

_drag_active = False
_drag_tool: str | None = None
_drag_brush: str | None = None
_drag_end: float | None = None
_drag_wall = 0.0
_drag_span_phase_ms = 0.0
_input_moves = 0
_span_stack: list = []

_op_stack: list = []
_top_op = None
_pending_op = None
_arm: Arm | None = None
_last_op: tuple[str, float] | None = None

_preview: PreviewSession | None = None

# (end_time, ms, op_label, detail) for recent ops, phases, spans and collections.
_recent: deque = deque(maxlen=_RECENT_MAXLEN)
_gc_t0: float | None = None


# ----------------------------------------------------------------------
# the sink
# ----------------------------------------------------------------------


def _render(stamp: datetime, text: str) -> str:
    return f"[{stamp.strftime('%H:%M:%S')}] {text}"


def _write(text: str) -> None:
    stamp = datetime.now()
    _ring.append((stamp, text))
    rendered = _render(stamp, text)
    notes = []
    mirror_error = _mirror(rendered)
    if mirror_error is not None:
        notes.append(f"perf trace: file mirror off ({mirror_error})")
    for listener in list(_listeners):
        try:
            listener(rendered)
        except Exception as exc:  # a listener must never break recording
            if listener in _listeners:
                _listeners.remove(listener)
                notes.append(f"perf trace: listener removed ({type(exc).__name__}: {exc})")
    # After the loop, so every listener sees this entry before a note about it.
    for note in notes:
        _write(note)


def _mirror(rendered: str) -> Exception | None:
    """Appends to the file mirror; a failure turns it off and is returned."""
    global _mirror_file, _mirror_path
    if _mirror_path is None:
        return None
    try:
        if _mirror_file is None:
            _mirror_file = open(_mirror_path, "a", encoding="utf-8")
        _mirror_file.write(rendered + "\n")
        _mirror_file.flush()
    except (OSError, ValueError) as exc:
        _mirror_path = None
        _close_mirror()
        return exc
    return None


def _close_mirror() -> None:
    global _mirror_file
    if _mirror_file is not None:
        try:
            _mirror_file.close()
        except OSError:
            pass
    _mirror_file = None


def set_file_mirror(path: str | os.PathLike | None) -> None:
    """Mirrors every later entry to `path` (appended), or stops with None.
    `DAUBED_PERF_TRACE_FILE` sets it at import."""
    global _mirror_path
    _close_mirror()
    _mirror_path = None if path is None else os.fspath(path)


def entries() -> list[tuple[datetime, str]]:
    """(wall time, text) per entry, oldest first."""
    return list(_ring)


def count_entries() -> int:
    """How many entries the ring holds, without copying it."""
    return len(_ring)


def text(last: int | None = None) -> str:
    """Every entry as rendered, oldest first, one `[HH:MM:SS]` per entry;
    only the newest `last` when given."""
    entries = list(_ring) if last is None else list(_ring)[-last:] if last > 0 else []
    return "\n".join(_render(stamp, entry) for stamp, entry in entries)


def clear() -> None:
    _ring.clear()


def add_listener(listener: Callable[[str], None]) -> None:
    """Called on the GUI thread with each new entry, rendered. One that raises
    is removed, and its removal is noted once as an entry."""
    if listener not in _listeners:
        _listeners.append(listener)


def remove_listener(listener: Callable[[str], None]) -> None:
    if listener in _listeners:
        _listeners.remove(listener)


def mark(note: str) -> None:
    """The dialog's marker. Writes what is pending first, so the marker sits
    between what came before it and what comes after."""
    if not _enabled or not _on_gui():
        return
    _drain()
    if not _drag_active:
        _write_pending_op()
        _flush_view()
    _write(f"perf mark: {note}")


def env(pairs: Iterable[tuple[str, object]]) -> None:
    """`perf env: key value, ...`. Safe on any thread."""
    if not _enabled:
        return
    line = "perf env: " + ", ".join(f"{key} {value}" for key, value in pairs)
    if _on_gui():
        _drain()
        _write(line)
    else:
        _raw.append(("env", line))


def drain() -> None:
    """Routes what other threads queued now rather than at the next hook that
    drains; the heartbeat calls it, so a worker's `perf env` does not wait."""
    if _enabled and _on_gui():
        _drain()


# ----------------------------------------------------------------------
# cross-thread sinks and their drain
# ----------------------------------------------------------------------


def _on_gc(gc_phase: str, info: dict) -> None:
    """The gc.callbacks hook. May run on any thread: queue append only."""
    global _gc_t0
    if not _enabled:
        _gc_t0 = None
        return
    now = _now()
    if gc_phase == "start":
        _gc_t0 = now
        return
    if _gc_t0 is None:
        return
    ms = (now - _gc_t0) * 1000
    _gc_t0 = None
    generation = info.get("generation")
    if generation == 2 or ms >= YOUNG_GC_MIN_MS:
        _raw.append(("gc", now, ms, generation))


def set_gc_hook(on: bool) -> None:
    """Installs or removes the gc.callbacks hook; installing twice is one hook."""
    installed = _on_gc in gc.callbacks
    if on and not installed:
        gc.callbacks.append(_on_gc)
    elif not on and installed:
        gc.callbacks.remove(_on_gc)


def pool_run(pool: str, bands: int, workers: int, wall_ms: float, busy_ms: float,
             wait_ms: float, on_done_ms: float = 0.0) -> None:
    """One run of a band or tile pool, from any thread: `busy_ms` is the bands'
    summed time, `wait_ms` the longest wait from submit to a band's start,
    `on_done_ms` the caller's per-band callbacks. `workers` of 1 is inline."""
    if not _enabled:
        return
    figures = (bands, workers, wall_ms, busy_ms, wait_ms, on_done_ms)
    if _on_gui():
        _target_extras().add_pool(pool, *figures)
    else:
        _raw.append(("pool", pool, *figures))


class _PoolTimer:
    """One pool run, reported through pool_run() on exit, raised or not.
    Workers append to `_bands` with no lock: a list append is atomic."""

    __slots__ = ("_bands", "_name", "_on_done_s", "_t0", "_workers")

    def __init__(self, name: str, workers: int) -> None:
        self._name = name
        self._workers = workers
        # (submitted, start, end) per band that ran.
        self._bands: list[tuple[float, float, float]] = []
        self._on_done_s = 0.0

    def __enter__(self) -> Self:
        self._t0 = _now()
        return self

    def __exit__(self, *exc) -> None:
        wall_ms = (_now() - self._t0) * 1000
        bands = list(self._bands)
        busy_ms = sum(end - start for _, start, end in bands) * 1000
        wait_ms = 0.0
        if self._workers > 1:
            wait_ms = max((start - submitted for submitted, start, _ in bands), default=0.0) * 1000
        pool_run(self._name, len(bands), self._workers, wall_ms, busy_ms, max(0.0, wait_ms),
                 self._on_done_s * 1000)

    def _timed(self, fn, submitted: float, *args):
        start = _now()
        try:
            return fn(*args)
        finally:
            self._bands.append((submitted, start, _now()))

    def wrap(self, fn):
        """`fn`, timed per call, each call counted as submitted now: for an
        inline loop or an executor's `map`, which submits every band at once."""
        return partial(self._timed, fn, _now())

    def submitter(self, executor):
        """`executor.submit` with the band timed, its wait counted from this submit."""
        timed = self._timed

        def submit(fn, *args):
            return executor.submit(timed, fn, _now(), *args)

        return submit

    def on_done(self, fn):
        """`fn`, a per-band callback on the calling thread, timed apart from the bands."""

        def timed(*args):
            start = _now()
            try:
                return fn(*args)
            finally:
                self._on_done_s += _now() - start

        return timed


def pool_timer(pool: str, workers: int):
    """Brackets one pool run, from any thread: `with pool_timer(...) as
    timer:`, where `timer` is None unless recording, so a caller picks its
    timed path once per run. `workers` of 1 is the inline path."""
    if not _enabled:
        return _NULL
    return _PoolTimer(pool, workers)


def preview_built(key: str, build_ms: float, cancelled: bool) -> None:
    """A preview build finished or was cancelled, from any thread."""
    if not _enabled:
        return
    _raw.append(("built", key, build_ms, cancelled))
    if _on_gui():
        _drain()


def _op_label() -> str | None:
    return _op_stack[-1].label if _op_stack else None


def _target_extras() -> Extras:
    """Where a composite, pool run or collection seen now belongs: the open
    repaint's line, else the open op's, else the next drag or view line."""
    if _paint_extras is not None:
        return _paint_extras
    if _top_op is not None:
        return _top_op.extras
    return _pending_extras


def _drain() -> None:
    """Routes what other threads queued. GUI thread only."""
    while _raw:
        item = _raw.popleft()
        kind = item[0]
        if kind == "gc":
            _, end, ms, generation = item
            _recent.append((end, ms, _op_label(), f"gc gen{generation}"))
            if generation == 2:
                _target_extras().gc.add(ms)
        elif kind == "pool":
            target = _preview.extras if _preview is not None else _target_extras()
            target.add_pool(*item[1:])
        elif kind == "built":
            _, _key, build_ms, cancelled = item
            if _preview is not None:
                if cancelled:
                    _preview.cancelled += 1
                else:
                    _preview.builds.append(build_ms)
        elif kind == "env":
            _write(item[1])


# ----------------------------------------------------------------------
# phases, spans, repaints
# ----------------------------------------------------------------------


def _record(name: str, elapsed_ms: float) -> None:
    global _drag_span_phase_ms
    # A sub-phase stays out of the stall buffer: its parent covers the time,
    # and one per dab would evict a drag's earlier entries.
    if name not in _SUB_PHASES:
        _recent.append((_now(), elapsed_ms, _op_label(), name))
        if _span_stack and _drag_active:
            _drag_span_phase_ms += elapsed_ms
    if name not in _current_step and name not in _phase_sums:
        _phase_order.append(name)
    _current_step[name] = _current_step.get(name, 0.0) + elapsed_ms


class _PhaseTimer:
    __slots__ = ("_name", "_t0")

    def __init__(self, name: str) -> None:
        self._name = name

    def __enter__(self) -> Self:
        _open_phases.append(self._name)
        self._t0 = _now()
        return self

    def __exit__(self, *exc) -> None:
        elapsed_ms = (_now() - self._t0) * 1000
        if self._name in _open_phases:
            _open_phases.remove(self._name)
        _record(self._name, elapsed_ms)


class _RepaintTimer:
    """phase("repaint"): the canvas's own paint, counted per call rather than
    per step, since Qt paints after an update is scheduled, never inside it."""

    __slots__ = ("_t0", "_top")

    def __enter__(self) -> Self:
        global _repaint_depth, _paint_target, _paint_extras
        self._top = _repaint_depth == 0
        _repaint_depth += 1
        if self._top:
            _expire_arm()
            if _arm is not None and _arm.paint is None and not _drag_active and _top_op is None:
                _arm.paint = PaintAgg()
                _paint_target, _paint_extras = _arm.paint, _arm.extras
            else:
                _paint_target, _paint_extras = _paint, _pending_extras
            _repaint_stack.clear()
        self._t0 = _now()
        return self

    def __exit__(self, *exc) -> None:
        global _repaint_depth, _paint_target, _paint_extras, _cause
        end = _now()
        ms = (end - self._t0) * 1000
        # Clamped: a reset() inside an open paint must not leave a negative depth.
        _repaint_depth = max(0, _repaint_depth - 1)
        if not self._top:
            return
        _recent.append((end, ms, _op_label(), "repaint"))
        target = _paint_target if _paint_target is not None else _paint
        target.repaints.append(ms)
        _paint_target = _paint_extras = None
        armed = _arm is not None and target is _arm.paint
        if not armed:
            name = _cause or "other"
            target.causes[name] = target.causes.get(name, 0) + 1
        _cause = None
        if armed:
            if _viewport_depth:
                _arm.awaiting_viewport = True
            else:
                _close_arm(None)
        _schedule_idle()


def _nested_op() -> _OpTimer | None:
    """The innermost open op when it is a phase of an outer op or drag."""
    return _op_stack[-1] if _op_stack and not _op_stack[-1].top else None


def _nest_base() -> str | None:
    """What a phase opened now nests under: the innermost open phase, or the
    nested op if it opened after that phase. None at the top level."""
    inner = _nested_op()
    if inner is not None and len(_open_phases) <= inner.depth:
        return inner.name
    return _open_phases[-1] if _open_phases else None


def _sub(parent: str, name: str) -> _PhaseTimer:
    full = f"{parent}.{name}"
    _SUB_PHASES.add(full)
    return _PhaseTimer(full)


def phase(name: str):
    """A named part of the open step or op. Inside a nested op it is that
    op's sub-phase (`undo.history`), since the op's own phase counts it."""
    if not _enabled or not _on_gui():
        return _NULL
    if name == "repaint":
        return _RepaintTimer()
    if _nested_op() is not None:
        return _sub(_nest_base(), name)
    return _PhaseTimer(name)


def sub_phase(parent: str, name: str):
    """A split of the open phase `parent`, recorded as `parent.name`. It prints
    beside its parent but stays out of ms/step and untimed, which already
    count the parent. Null when `parent` isn't open."""
    if not _enabled or not _on_gui():
        return _NULL
    # Innermost first; inside a nested op `parent` is open as `<op>.parent`.
    for open_name in reversed(_open_phases):
        if open_name == parent or open_name.endswith("." + parent):
            return _sub(open_name, name)
    return _NULL


def inner_phase(name: str):
    """A phase of its own with no phase open, else a sub-phase of the
    innermost open one. For a call reached both ways (an invalidate from a
    tool's handler or from an op), so it is never counted twice."""
    if not _enabled or not _on_gui():
        return _NULL
    base = _nest_base()
    if base is not None:
        return _sub(base, name)
    return phase(name)


class _SpanTimer:
    """span()'s timer. `_mark` is where its not-yet-credited wall time starts:
    _credit_open_span() moves it when a drag line prints before it exits."""

    __slots__ = ("_mark", "_name", "_t0")

    def __init__(self, name: str) -> None:
        self._name = name

    def __enter__(self) -> Self:
        self._t0 = self._mark = _now()
        _span_stack.append(self)
        return self

    def __exit__(self, *exc) -> None:
        global _drag_wall
        end = _now()
        if self in _span_stack:
            _span_stack.remove(self)
        if not _span_stack and _drag_active:
            _drag_wall += (end - self._mark) * 1000
        _recent.append((end, (end - self._t0) * 1000, _op_label(), _SPAN + self._name))


def span(name: str):
    """Wall time of a whole handler, for the drag line's `wall`/`untimed` and
    the stall window; never a phase, so wrapping phases double-counts nothing.
    A span nested in another adds only to the stall window."""
    if not _enabled or not _on_gui():
        return _NULL
    return _SpanTimer(name)


def _credit_open_span() -> None:
    """Adds the outermost open span's wall so far to the drag: the release
    span is still open when the drag line prints."""
    global _drag_wall
    if _span_stack and _drag_active:
        now = _now()
        outer = _span_stack[0]
        _drag_wall += (now - outer._mark) * 1000
        outer._mark = now


class _RepaintPhaseTimer:
    __slots__ = ("_full", "_t0", "_target")

    def __init__(self, name: str, target: PaintAgg) -> None:
        self._full = ".".join([*_repaint_stack, name])
        self._target = target
        _repaint_stack.append(name)

    def __enter__(self) -> Self:
        self._t0 = _now()
        return self

    def __exit__(self, *exc) -> None:
        ms = (_now() - self._t0) * 1000
        if _repaint_stack:
            _repaint_stack.pop()
        agg = self._target.phases.setdefault(self._full, [0, 0.0])
        agg[0] += 1
        agg[1] += ms
        if not _repaint_stack:
            self._target.top_ms += ms


def repaint_phase(name: str):
    """A part of the open repaint, printed in its brackets. One opened inside
    another prints as `outer.inner` and stays out of `other`, which the outer
    one already accounts for. Null outside a repaint."""
    if not _enabled or not _on_gui() or _paint_target is None:
        return _NULL
    return _RepaintPhaseTimer(name, _paint_target)


class _ViewportTimer:
    __slots__ = ("_t0",)

    def __enter__(self) -> Self:
        global _viewport_depth
        _viewport_depth += 1
        self._t0 = _now()
        return self

    def __exit__(self, *exc) -> None:
        global _viewport_depth
        end = _now()
        ms = (end - self._t0) * 1000
        _viewport_depth = max(0, _viewport_depth - 1)
        if _viewport_depth:
            return  # a nested event is inside the outer one's sample
        _recent.append((end, ms, _op_label(), "viewport paint"))
        if _arm is not None and _arm.awaiting_viewport:
            _close_arm(ms)
        else:
            _paint.viewport.append(ms)
        _schedule_idle()


def viewport_paint():
    """Wall time of one whole viewport paint event: the canvas repaint inside
    it, the overlays and Qt's own traversal. Overlaps `repaint`, never adds."""
    if not _enabled or not _on_gui():
        return _NULL
    return _ViewportTimer()


def repaint_cause(name: str) -> None:
    """Names why the next repaint happens (`ants`, `edit`, `preview`,
    `scroll`). The first one set since the last repaint wins."""
    global _cause
    if not _enabled or not _on_gui():
        return
    if _cause is None:
        _cause = name


def composite_done(kind: str, width: int, height: int, bands: int = 1) -> None:
    """One compositor pass: `kind` is how much it redid (`narrow`, `split`,
    `full`, `full-initial`, `full-unacknowledged`), over a width x height
    rect in `bands` bands."""
    if not _enabled or not _on_gui():
        return
    _target_extras().add_composite(kind, width, height, bands)


def note(text: str) -> None:
    """A detail for the open op's line (an open's `PNG image 4096x4096`), else
    the next drag or view line's."""
    if not _enabled or not _on_gui():
        return
    _target_extras().add_note(text)


def count(name: str, n: int = 1) -> None:
    """Counts an event (a save's replace `retries`) on the open op's line,
    else the next drag or view line's."""
    if not _enabled or not _on_gui():
        return
    _target_extras().add_count(name, n)


def note_move() -> None:
    """A mouse move reached the canvas during a drag, whether or not it reached the tool."""
    global _input_moves
    if _enabled and _drag_active and _on_gui():
        _input_moves += 1


# ----------------------------------------------------------------------
# ops
# ----------------------------------------------------------------------


def _expire_arm() -> None:
    """An arm no repaint claimed within ARM_EXPIRY_S prints `then paint none`."""
    if _arm is not None and _arm.paint is None and _now() - _arm.at >= ARM_EXPIRY_S:
        _close_arm(None)


def _close_arm(viewport_ms: float | None) -> None:
    global _arm
    arm, _arm = _arm, None
    if _pending_op is not None and arm is not None:
        _pending_op.add_then(arm, viewport_ms)


def _write_pending_op() -> None:
    """Writes the pending `perf op` line, an unclaimed arm resolved as none."""
    global _pending_op
    if _arm is not None and _arm.paint is None:
        _close_arm(None)
    if _pending_op is not None:
        _write(_pending_op.line(_SUB_PHASES))
        _pending_op = None


def flush_pending_op() -> None:
    """Writes the pending `perf op` line now, for a reader of the trace (the
    dialog, before copying). Not gated on recording: the line was recorded
    while it was on."""
    if not _on_gui():
        return
    _drain()
    _write_pending_op()


class _OpTimer:
    """A top-level op, or one nested in an op or drag, which records as a
    phase `name` there and holds the phases opened inside it as its own
    sub-phases; `depth` is how many phases were open when it began."""

    __slots__ = ("_t0", "depth", "extras", "label", "name", "top")

    def __init__(self, label: str) -> None:
        self.label = label

    def __enter__(self) -> Self:
        global _top_op, _current_step, _phase_order
        # Top-level only outside a drag and any other op; otherwise a phase.
        self.top = not _drag_active and _top_op is None
        # Collections from before this op belong to whatever was open then.
        _drain()
        if not self.top:
            # Under the open phase or nested op, if any, so the outer counts it once.
            base = _nest_base()
            self.name = self.label if base is None else f"{base}.{self.label}"
            if base is not None:
                _SUB_PHASES.add(self.name)
            self.depth = len(_open_phases)
        if self.top:
            self.extras = Extras()
            # The next op ends the previous one's arm.
            if _arm is not None and _arm.paint is None:
                _close_arm(None)
            if _pending_op is None or _pending_op.label != self.label:
                _write_pending_op()
                _flush_view()
            # Hover phases since the last flush, not part of this op.
            _current_step = {}
            _phase_order = [name for name in _phase_order if name in _phase_sums]
            _top_op = self
        _op_stack.append(self)
        self._t0 = _now()
        return self

    def __exit__(self, *exc) -> None:
        global _top_op, _current_step, _phase_order, _pending_op, _last_op, _arm
        end = _now()
        total_ms = (end - self._t0) * 1000
        _drain()
        # Popped unconditionally: an op that raised must not leave itself open.
        if self in _op_stack:
            _op_stack.remove(self)
        _recent.append((end, total_ms, self.label, None))
        if not self.top:
            _record(self.name, total_ms)
            return
        _last_op = (self.label, end)
        _top_op = None
        phases = _current_step
        _current_step = {}
        _phase_order = [name for name in _phase_order if name in _phase_sums]
        if _pending_op is None:
            _pending_op = PendingOp(self.label)
        _pending_op.add(phases, self.extras, total_ms)
        _arm = Arm(end)
        _schedule_idle()


class _SameOp:
    """A nested op with the open op's own label: adds nothing."""

    __slots__ = ()

    def __enter__(self) -> None:
        return None

    def __exit__(self, *exc) -> None:
        return None


_SAME_OP = _SameOp()


def _slug(label: str) -> str:
    return label.lower().replace(" ", "-").replace("_", "-")


def op(label: str):
    """Brackets a one-shot action for a `perf op` line. The label is slugged
    (`Gaussian Blur` and `gaussian_blur` both become `gaussian-blur`)."""
    if not _enabled or not _on_gui():
        return _NULL
    label = _slug(label)
    if _op_stack and _op_stack[-1].label == label:
        return _SAME_OP
    return _OpTimer(label)


# ----------------------------------------------------------------------
# previews
# ----------------------------------------------------------------------


def _preview_session(key: str) -> PreviewSession:
    global _preview
    if _preview is None:
        _preview = PreviewSession(key)
    return _preview


def preview_requested(key: str) -> None:
    """The canvas asked for a preview build of operation `key`."""
    if not _enabled or not _on_gui():
        return
    session = _preview_session(key)
    session.requests += 1
    if session.waiting_since is None:
        session.waiting_since = _now()


def preview_shown(key: str) -> None:
    """A paint showed a built preview. Measures from the oldest request the
    display had not answered; a second call with no new request adds nothing."""
    if not _enabled or not _on_gui():
        return
    _drain()
    session = _preview
    if session is None or session.waiting_since is None:
        return
    session.shown.append((_now() - session.waiting_since) * 1000)
    session.waiting_since = None


class _PreviewGuiTimer:
    __slots__ = ("_session", "_t0")

    def __init__(self, session: PreviewSession) -> None:
        self._session = session

    def __enter__(self) -> Self:
        self._t0 = _now()
        return self

    def __exit__(self, *exc) -> None:
        self._session.gui.append((_now() - self._t0) * 1000)


def preview_gui(key: str):
    """Times the GUI thread's handling of one built preview (`gui G mean`).
    Null with no session open: a build in flight when recording started has
    no request to answer, and a session opened here would swallow pool runs."""
    if not _enabled or not _on_gui() or _preview is None:
        return _NULL
    return _PreviewGuiTimer(_preview)


def preview_session_end(label: str, join_ms: float | None = None) -> None:
    """The preview was removed: writes its `perf preview` line, with the wait
    for the build thread at removal as `join on close`. Nothing without a
    request. The label is slugged as an op's is."""
    global _preview
    if not _enabled or not _on_gui():
        return
    _drain()
    session, _preview = _preview, None
    if session is None or not session.requests:
        return
    _write(session.line(_slug(label), join_ms))


# ----------------------------------------------------------------------
# drags, view lines, stalls
# ----------------------------------------------------------------------


def _platform_text() -> str:
    """`, platform X` once a QGuiApplication exists, read without importing Qt."""
    qtgui = sys.modules.get("PyQt5.QtGui")
    if qtgui is None:
        return ""
    app_cls = qtgui.QGuiApplication
    name = app_cls.platformName() if app_cls.instance() is not None else ""
    return f", platform {name}" if name else ""


def _schedule_idle() -> None:
    """Restarts the quiet timer outside a drag, and writes the view line
    itself once one has covered VIEW_CAP_S, since quiet may never come."""
    global _view_since
    if _drag_active:
        return
    now = _now()
    if _view_since is None:
        _view_since = now
    elif now - _view_since >= VIEW_CAP_S and _arm is None and _paint_target is None:
        _write_pending_op()
        _flush_view()
        return
    if _idle_scheduler is not None:
        _idle_scheduler()


def _take_extras() -> list[str]:
    global _pending_extras
    _drain()
    parts = _pending_extras.parts()
    _pending_extras = Extras()
    return parts


def _flush_view() -> None:
    """Writes repaints and extras owed to no drag or op as a `perf view` line."""
    global _paint, _view_since
    _drain()
    parts = []
    if _paint.any():
        parts.append(_paint.text())
    parts.extend(_take_extras())
    cause = _paint.cause_text()
    if cause:
        parts.append(cause)
    if parts:
        _write(f"perf view: {', '.join(parts)}")
    _paint = PaintAgg()
    _view_since = None


def step() -> None:
    """Closes the current drag step and starts the next. A no-op while the
    current step recorded no phases, and outside a drag (a stroke recording
    joined midway), whose steps would otherwise inflate the next drag."""
    global _current_step
    if not _enabled or not _on_gui() or not _drag_active or not _current_step:
        return
    _step_totals.append(sum(ms for name, ms in _current_step.items() if name not in _SUB_PHASES))
    for phase_name, elapsed_ms in _current_step.items():
        _phase_sums[phase_name] = _phase_sums.get(phase_name, 0.0) + elapsed_ms
    _current_step = {}


def begin_drag(tool: str, brush: str | None = None) -> None:
    """A stroke starts, before the tool's press handler. `brush` ("9 round")
    goes on the drag header, None for a brushless tool. Ends the previous op's
    arm and writes what is pending, so the drag line holds only the drag."""
    global _drag_active, _current_step, _phase_order, _drag_wall, _drag_span_phase_ms
    global _input_moves, _drag_brush, _drag_tool, _step_totals, _phase_sums
    if not _enabled or not _on_gui():
        return
    if _drag_active:
        end_drag()
    _write_pending_op()
    _flush_view()
    # Hover phases and any steps since the last drag line, not part of this drag.
    _current_step = {}
    _step_totals = []
    _phase_sums = {}
    _phase_order = []
    _drag_tool = tool
    _drag_brush = brush
    _input_moves = 0
    _drag_wall = 0.0
    _drag_span_phase_ms = 0.0
    _drag_active = True


def end_drag(label: str | None = None) -> None:
    """The stroke ended, however it ended. Writes the drag line under `label`,
    else the tool given to `begin_drag()`. A press that never stepped but
    recorded phases (a click) is a one-step drag."""
    global _drag_active, _drag_end
    if not _enabled or not _on_gui() or not _drag_active:
        return
    if not _step_totals:
        step()
    _credit_open_span()
    name = label or _drag_tool or "drag"
    _drag_active = False
    _drag_end = _now()
    if _step_totals:
        flush(name)


def flush_idle(force: bool = False) -> None:
    """The quiet timer's target: writes the pending op line and the repaints
    recorded outside any drag as a `perf view` line. While the last op's arm
    is live it waits and asks to be called again, unless `force`, which ends
    the arm as `then paint none` (recording stopping)."""
    if not _enabled or not _on_gui() or _drag_active:
        return
    _drain()
    _expire_arm()
    if _arm is not None and not force:
        if _idle_scheduler is not None:
            _idle_scheduler()
        return
    _write_pending_op()
    _flush_view()


def flush(label: str) -> None:
    """Writes the accumulated drag as one entry, then resets the drag state.
    A no-op with no closed step and no repaint."""
    global _current_step, _step_totals, _phase_sums, _phase_order, _drag_wall
    global _drag_span_phase_ms, _input_moves, _drag_brush, _paint
    if not _enabled or not _on_gui():
        return
    _credit_open_span()
    n = len(_step_totals)
    brush = f", brush {_drag_brush}" if _drag_brush else ""
    _drag_brush = None
    if n == 0 and not _paint.any():
        _current_step = {}
        return
    _write_pending_op()
    extras = _take_extras()
    if _input_moves:
        extras.append(f"input: moves {_input_moves}")
    lines = []
    tail = _platform_text()
    if n:
        if _paint.repaints:
            tail += f", {n / len(_paint.repaints):.2f} steps/repaint"
        total = sum(_step_totals)
        wall = ""
        if _drag_wall:
            untimed = max(0.0, _drag_wall - _drag_span_phase_ms)
            wall = f", wall {_drag_wall:.0f}ms, untimed {untimed:.0f}ms"
        lines.append(
            f"perf drag {label}: {n} steps, {total:.0f}ms total, {total / n:.1f}ms/step "
            f"(max {max(_step_totals):.1f}){wall}{brush}{tail}"
        )
        lines.append("  | " + " ".join(
            f"{name} {_phase_sums[name] / n:.1f}" for name in _phase_order if name in _phase_sums
        ))
        if _current_step:
            # Phases after the last step: the release handler's own split.
            lines.append("  | end: " + " ".join(f"{k} {ms:.1f}" for k, ms in _current_step.items()))
        if _paint.any():
            lines.append(f"  | {_paint.text()}")
    else:
        lines.append(f"perf {label}: {_paint.text()}{''.join(f', {e}' for e in extras)}{tail}")
        extras = []
    lines.extend(f"  | {e}" for e in extras)
    _write("\n".join(lines))
    _current_step = {}
    _step_totals = []
    _phase_sums = {}
    _phase_order = []
    _drag_wall = 0.0
    _drag_span_phase_ms = 0.0
    _input_moves = 0
    _paint = PaintAgg()


def stall(late_ms: float, gui_cpu_ms: float | None = None,
          process_cpu_ms: float | None = None) -> None:
    """The heartbeat fired `late_ms` late. Attributed to the outermost op and
    the most specific phase or span that ended inside the stall and covered
    at least half of it; then the CPU split and the window's covered time."""
    if not _enabled or not _on_gui():
        return
    _drain()
    now = _now()
    window_start = now - late_ms / 1000
    best_op = None
    best_detail = None
    gc_in_window = GcAgg()
    intervals: list[tuple[float, float]] = []
    by_name: dict[str, float] = {}
    for end, ms, label, detail in _recent:
        if end < window_start:
            continue
        if detail == "gc gen2":
            gc_in_window.add(ms)
        if detail is not None and not detail.startswith(_SPAN):
            start = max(end - ms / 1000, window_start)
            intervals.append((start, end))
            by_name[detail] = by_name.get(detail, 0.0) + (end - start) * 1000
        if ms < late_ms / 2:
            continue
        if detail is None:
            if best_op is None or ms > best_op[1]:
                best_op = (label, ms)
        elif best_detail is None or ms < best_detail[1]:
            best_detail = (detail, ms, label)
    if best_op is not None:
        if best_detail is not None and best_detail[2] == best_op[0]:
            cause = f"in op {best_op[0]}: {best_detail[0]}"
        else:
            cause = f"in op {best_op[0]}"
    elif best_detail is not None:
        cause = f"in {best_detail[0]}"
    elif _drag_active or (_drag_end is not None and _drag_end >= window_start):
        cause = "untimed, during a drag"
    elif _last_op is not None:
        cause = f"untimed, last op {_last_op[0]} {(now - _last_op[1]) * 1000:.0f}ms ago"
    else:
        cause = "untimed, no op yet"
    gc_text = gc_in_window.text()
    if gc_text and not cause.endswith("gc gen2"):
        cause += f"; {gc_text}"
    if gui_cpu_ms is not None:
        cause += f"; gui cpu {gui_cpu_ms:.0f} of {late_ms:.0f}"
        if process_cpu_ms is not None:
            cause += f", process cpu {process_cpu_ms:.0f}"
    # Full, and its oldest entry inside the window: older ones in it were evicted.
    truncated = len(_recent) == _recent.maxlen and _recent[0][0] > window_start
    cause += f"; {covered_text(intervals, by_name, late_ms, truncated)}"
    _write(f"perf stall {late_ms:.0f}ms ({cause})")


# ----------------------------------------------------------------------
# tests
# ----------------------------------------------------------------------


def _fresh_state() -> dict[str, object]:
    """Every recorded-state global at its empty value (not `_enabled` or the
    idle scheduler). Tests reset from this, so a new global cannot be missed
    at one of several hand-kept reset sites."""
    return {
        "_ring": deque(maxlen=RING_MAX_ENTRIES),
        "_listeners": [],
        "_mirror_path": None,
        "_mirror_file": None,
        "_raw": deque(),
        "_current_step": {},
        "_step_totals": [],
        "_phase_sums": {},
        "_phase_order": [],
        "_open_phases": [],
        "_SUB_PHASES": set(),
        "_paint": PaintAgg(),
        "_pending_extras": Extras(),
        "_paint_target": None,
        "_paint_extras": None,
        "_repaint_depth": 0,
        "_repaint_stack": [],
        "_viewport_depth": 0,
        "_cause": None,
        "_view_since": None,
        "_drag_active": False,
        "_drag_tool": None,
        "_drag_brush": None,
        "_drag_end": None,
        "_drag_wall": 0.0,
        "_drag_span_phase_ms": 0.0,
        "_input_moves": 0,
        "_span_stack": [],
        "_op_stack": [],
        "_top_op": None,
        "_pending_op": None,
        "_arm": None,
        "_last_op": None,
        "_preview": None,
        "_recent": deque(maxlen=_RECENT_MAXLEN),
        "_gc_t0": None,
    }


# What enable()'s switch keeps: the written entries, their readers, the mirror, and names only.
_KEPT_ON_SWITCH = frozenset({"_ring", "_listeners", "_mirror_path", "_mirror_file", "_SUB_PHASES"})


def reset() -> None:
    """Drops everything recorded, written or not, closes the file mirror and
    removes the listeners. For tests."""
    _close_mirror()
    globals().update(_fresh_state())
