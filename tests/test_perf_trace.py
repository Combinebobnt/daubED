"""The perf trace recorder, Qt-free, against a fake clock.

Every figure here comes from `_Clock`, installed as `perf_trace._now`, which
is the only place the module reads time, so each line can be asserted whole.
`_platform_text` is pinned to "" because Qt may already be loaded in this
worker by an earlier test, and the platform it reports is not this file's
business.
"""

from __future__ import annotations

import ast
import gc
import threading
from pathlib import Path

import pytest

from daubed import perf_trace


class _Clock:
    def __init__(self) -> None:
        self.t = 100.0

    def now(self) -> float:
        return self.t

    def advance(self, ms: float) -> None:
        self.t += ms / 1000


@pytest.fixture(autouse=True)
def fresh_trace(monkeypatch):
    perf_trace.reset()
    monkeypatch.setattr(perf_trace, "_idle_scheduler", None)
    monkeypatch.setattr(perf_trace, "_platform_text", lambda: "")
    assert perf_trace._on_gc not in gc.callbacks, "a test left the gc hook installed"
    yield
    perf_trace.set_gc_hook(False)


@pytest.fixture
def clock(monkeypatch):
    fake = _Clock()
    monkeypatch.setattr(perf_trace, "_now", fake.now)
    perf_trace.enable(True)
    yield fake
    perf_trace.enable(False)


def _lines() -> list[str]:
    # Each entry starts `[HH:MM:SS] `; a drag entry spans several lines.
    return [line.split("] ", 1)[-1] if line.startswith("[") else line
            for line in perf_trace.text().splitlines()]


def _timed_phase(clock, name: str, ms: float) -> None:
    with perf_trace.phase(name):
        clock.advance(ms)


def _repaint(clock, ms: float, parts: tuple[tuple[str, float], ...] = ()) -> None:
    with perf_trace.phase("repaint"):
        for name, part_ms in parts:
            with perf_trace.repaint_phase(name):
                clock.advance(part_ms)
        clock.advance(ms - sum(part_ms for _, part_ms in parts))


def _on_thread(fn) -> None:
    worker = threading.Thread(target=fn)
    worker.start()
    worker.join()


# --- zero cost when off ------------------------------------------------------


def test_recording_is_off_unless_asked_for():
    """conftest pops `DAUBED_PERF_TRACE` before the import, so this is the
    module's own default and not the developer's shell."""
    assert perf_trace.is_enabled() is False


def test_every_context_manager_hook_is_the_shared_null_while_off():
    with perf_trace.phase("tool"):
        assert perf_trace.sub_phase("tool", "stamp") is perf_trace._NULL
        assert perf_trace.inner_phase("invalidate") is perf_trace._NULL
    hooks = [
        perf_trace.phase("tool"),
        perf_trace.inner_phase("invalidate"),
        perf_trace.phase("repaint"),
        perf_trace.span("press"),
        perf_trace.op("undo"),
        perf_trace.repaint_phase("composite"),
        perf_trace.viewport_paint(),
        perf_trace.preview_gui("gaussian-blur"),
    ]
    assert all(hook is perf_trace._NULL for hook in hooks)


def test_a_session_with_recording_off_leaves_every_recorded_global_fresh(clock, tmp_path):
    perf_trace.enable(False)
    perf_trace.set_gc_hook(True)
    perf_trace.begin_drag("brush", "9 round")
    with perf_trace.span("press"), perf_trace.phase("tool"):
        with perf_trace.sub_phase("tool", "stamp"):
            clock.advance(3)
    perf_trace.note_move()
    perf_trace.step()
    perf_trace.end_drag("brush")
    with perf_trace.op("undo"), perf_trace.phase("history"):
        clock.advance(5)
    perf_trace.repaint_cause("ants")
    with perf_trace.viewport_paint():
        _repaint(clock, 10, (("composite", 4),))
        perf_trace.composite_done("narrow", 10, 10)
    perf_trace.pool_run("render", 4, 2, 10, 16, 0.5)
    _on_thread(lambda: perf_trace.pool_run("kernel", 4, 2, 10, 16, 0.5))
    perf_trace.preview_requested("invert")
    perf_trace.preview_built("invert", 4, False)
    perf_trace.preview_shown("invert")
    perf_trace.preview_session_end("invert", 1.0)
    perf_trace.env([("os", "Linux")])
    perf_trace.mark("hello")
    gc.collect()
    perf_trace.stall(300, 10, 20)
    perf_trace.flush("brush")
    perf_trace.flush_idle(force=True)
    perf_trace.flush_pending_op()
    for name, fresh in perf_trace._fresh_state().items():
        assert getattr(perf_trace, name) == fresh, name


# --- drags -------------------------------------------------------------------


def test_a_drag_reports_steps_per_step_phases_and_its_release(clock):
    perf_trace.begin_drag("brush", "9 round")
    for _ in range(4):
        perf_trace.note_move()
        _timed_phase(clock, "tool", 4)
        perf_trace.step()
    _timed_phase(clock, "tool", 6)
    perf_trace.end_drag()
    assert _lines() == [
        "perf drag brush: 4 steps, 16ms total, 4.0ms/step (max 4.0), brush 9 round",
        "  | tool 4.0",
        "  | end: tool 6.0",
        "  | input: moves 4",
    ]


def test_a_sub_phase_prints_beside_its_parent_and_stays_out_of_every_sum(clock):
    """The stamp split must not count the tool phase twice: not in ms/step,
    not in the drag's untimed, not in an op's untimed."""
    with perf_trace.span("press"):
        perf_trace.begin_drag("brush")
        with perf_trace.phase("tool"):
            with perf_trace.sub_phase("tool", "stamp"):
                clock.advance(4)
            clock.advance(1)
        perf_trace.step()
    with perf_trace.span("release"):
        clock.advance(20)
        perf_trace.end_drag()
    header, phases = _lines()
    assert header == (
        "perf drag brush: 1 steps, 5ms total, 5.0ms/step (max 5.0), wall 25ms, untimed 20ms"
    )
    assert phases == "  | tool.stamp 4.0 tool 5.0"

    with perf_trace.op("fill"):
        with perf_trace.phase("run"), perf_trace.sub_phase("run", "scan"):
            clock.advance(6)
        clock.advance(4)
    perf_trace.flush_pending_op()
    assert _lines()[-1] == "perf op fill: 10ms | run.scan 6.0 run 6.0 untimed 4.0 | then paint none"


def test_an_inner_phase_splits_the_open_phase_or_stands_alone(clock):
    """Inside the tool phase it is `tool.invalidate`, out of every sum; with
    no phase open it is a phase of its own."""
    perf_trace.begin_drag("brush")
    with perf_trace.phase("tool"):
        with perf_trace.inner_phase("invalidate"):
            clock.advance(2)
        clock.advance(3)
    perf_trace.step()
    perf_trace.end_drag()
    header, phases = _lines()
    assert header.startswith("perf drag brush: 1 steps, 5ms total, 5.0ms/step"), header
    assert phases == "  | tool.invalidate 2.0 tool 5.0"

    with perf_trace.op("undo"):
        with perf_trace.inner_phase("invalidate"):
            clock.advance(4)
        clock.advance(1)
    perf_trace.flush_pending_op()
    assert _lines()[-1] == "perf op undo: 5ms | invalidate 4.0 untimed 1.0 | then paint none"


def test_a_sub_phase_is_null_without_its_parent_open(clock):
    assert perf_trace.sub_phase("tool", "stamp") is perf_trace._NULL
    with perf_trace.phase("invalidate"):
        assert perf_trace.sub_phase("tool", "stamp") is perf_trace._NULL


def test_a_click_that_never_moved_is_a_one_step_drag(clock):
    perf_trace.begin_drag("fill")
    _timed_phase(clock, "tool", 2)
    _timed_phase(clock, "tool", 30)
    perf_trace.end_drag()
    assert _lines() == [
        "perf drag fill: 1 steps, 32ms total, 32.0ms/step (max 32.0)", "  | tool 32.0"
    ]


def test_a_drag_carries_its_repaints_composites_and_steps_per_repaint(clock):
    perf_trace.begin_drag("pencil")
    for i in range(4):
        _timed_phase(clock, "tool", 1)
        perf_trace.step()
        if i % 2:
            _repaint(clock, 5, (("composite", 3), ("blit", 1)))
            perf_trace.composite_done("narrow", 100, 100)
    perf_trace.end_drag()
    lines = _lines()
    assert lines[0] == (
        "perf drag pencil: 4 steps, 4ms total, 1.0ms/step (max 1.0), 2.00 steps/repaint"
    )
    assert lines[2] == (
        "  | repaint: 2 calls, 10ms total (max 5.0) [composite 6.0 x2; blit 2.0 x2; other 2.0]"
    )
    assert lines[3] == "  | composite: narrow 2 (0.02 Mpx)"


def test_a_record_switch_drops_a_drag_left_open_across_it(clock):
    """A live tool's stroke stays open while Record is unticked (the idle
    flush waits on a drag) and ends while off, where end_drag is a no-op.
    Ticked again, the next op is an op line, not a phase of a dead drag."""
    perf_trace.mark("before")
    perf_trace.begin_drag("brush")
    _timed_phase(clock, "tool", 2)
    perf_trace.step()
    perf_trace.repaint_cause("edit")
    perf_trace.enable(False)
    perf_trace.end_drag()
    kept = {"_ring", "_listeners", "_mirror_path", "_mirror_file", "_SUB_PHASES"}
    for name, fresh in perf_trace._fresh_state().items():
        if name not in kept:
            assert getattr(perf_trace, name) == fresh, name
    perf_trace.enable(True)
    with perf_trace.op("undo"):
        clock.advance(3)
    perf_trace.flush_pending_op()
    assert _lines() == ["perf mark: before", "perf op undo: 3ms | untimed 3.0 | then paint none"]


def test_switching_on_drops_what_an_op_closed_while_off_left_behind(clock):
    """An op's exit is not gated on recording, so one that closes after the
    switch off leaves a pending line; the switch back on must not write it."""
    with perf_trace.op("save"):
        perf_trace.enable(False)
        clock.advance(2)
    assert perf_trace._pending_op is not None
    perf_trace.enable(True)
    assert perf_trace._pending_op is None and perf_trace._arm is None
    perf_trace.flush_pending_op()
    assert _lines() == []


def test_steps_recorded_before_a_drag_began_do_not_inflate_the_next_drag(clock):
    """Recording turned on mid-stroke never saw the press, so those steps
    belong to no drag, and the release writes nothing."""
    for _ in range(3):
        _timed_phase(clock, "tool", 10)
        perf_trace.step()
    assert perf_trace._step_totals == []
    perf_trace.end_drag()
    perf_trace.begin_drag("brush")
    _timed_phase(clock, "tool", 1)
    perf_trace.step()
    perf_trace.end_drag()
    assert _lines() == [
        "perf drag brush: 1 steps, 1ms total, 1.0ms/step (max 1.0)", "  | tool 1.0"
    ]


# --- ops ---------------------------------------------------------------------


def test_an_op_prints_its_phases_untimed_and_the_paint_that_shows_it(clock):
    with perf_trace.op("undo"):
        _timed_phase(clock, "history", 3)
        _timed_phase(clock, "refresh", 2)
        clock.advance(1)
    clock.advance(20)
    with perf_trace.phase("repaint"):
        with perf_trace.repaint_phase("composite"):
            perf_trace.composite_done("full", 64, 32, 4)
            clock.advance(7)
        clock.advance(3)
    assert _lines() == [], "the op line waits for something else to happen"
    perf_trace.flush_pending_op()
    assert _lines() == [
        "perf op undo: 6ms | history 3.0 refresh 2.0 untimed 1.0 | "
        "then paint 10ms [composite 7.0 x1; other 3.0] (composite: full 1 (64x32, 4 bands))"
    ]


def test_same_label_ops_merge_with_their_paints(clock):
    for ms in (4, 8):
        with perf_trace.op("zoom"):
            clock.advance(ms)
        _repaint(clock, ms * 2)
    with perf_trace.op("open"):
        clock.advance(1)
    assert _lines() == [
        "perf op zoom x2: 12ms total, 6.0ms mean (max 8.0) | untimed 6.0 | "
        "then paint 12.0ms mean (max 16.0) x2"
    ]


def test_a_nested_op_is_a_phase_and_a_same_label_one_is_transparent(clock):
    with perf_trace.op("Apply"):
        with perf_trace.op("apply"):
            clock.advance(2)
        with perf_trace.op("history jump"):
            clock.advance(5)
    perf_trace.flush_pending_op()
    assert _lines() == ["perf op apply: 7ms | history-jump 5.0 untimed 2.0 | then paint none"]


def test_an_op_inside_a_drag_is_a_phase_of_the_stroke(clock):
    perf_trace.begin_drag("brush")
    with perf_trace.op("zoom"):
        clock.advance(3)
    perf_trace.step()
    perf_trace.end_drag()
    assert _lines()[1] == "  | zoom 3.0"
    assert perf_trace._arm is None and perf_trace._pending_op is None


def test_a_nested_ops_phases_are_its_sub_phases_and_the_outer_op_counts_them_once(clock):
    """A History panel jump's undo: 3 + 4 inside an 8 ms undo, 2 ms of the jump's own."""
    with perf_trace.op("history-jump"):
        with perf_trace.op("undo"):
            _timed_phase(clock, "history", 3)
            with perf_trace.inner_phase("refresh"):
                with perf_trace.sub_phase("refresh", "layers"):
                    clock.advance(1)
                clock.advance(3)
            clock.advance(1)
        clock.advance(2)
    perf_trace.flush_pending_op()
    assert _lines() == [
        "perf op history-jump: 10ms | undo.history 3.0 undo.refresh.layers 1.0 "
        "undo.refresh 4.0 undo 8.0 untimed 2.0 | then paint none"
    ]


def test_a_nested_ops_phases_inside_a_drag_step_count_once_in_ms_per_step_and_untimed(clock):
    """A Ctrl+Z mid-stroke, inside the step's handler: 3 + 1 ms of undo, a
    5 ms tool phase and 1 ms untimed in the second step."""
    perf_trace.begin_drag("brush")
    with perf_trace.span("move"):
        _timed_phase(clock, "tool", 5)
    perf_trace.step()
    with perf_trace.span("move"):
        with perf_trace.op("undo"):
            _timed_phase(clock, "history", 3)
            clock.advance(1)
        _timed_phase(clock, "tool", 5)
        clock.advance(1)
    perf_trace.step()
    perf_trace.end_drag()
    assert _lines()[:2] == [
        "perf drag brush: 2 steps, 14ms total, 7.0ms/step (max 9.0), wall 15ms, untimed 1ms",
        "  | tool 5.0 undo.history 1.5 undo 2.0",
    ]


def test_an_op_nested_inside_an_open_phase_is_a_sub_phase_of_it(clock):
    with perf_trace.op("apply-x"):
        with perf_trace.phase("run"):
            with perf_trace.op("zoom"):
                _timed_phase(clock, "refresh", 2)
            clock.advance(1)
        clock.advance(1)
    perf_trace.flush_pending_op()
    assert _lines() == [
        "perf op apply-x: 4ms | run.zoom.refresh 2.0 run.zoom 2.0 run 3.0 untimed 1.0 "
        "| then paint none"
    ]


def test_an_arm_no_paint_claims_in_time_prints_then_paint_none(clock):
    """The repaint after the expiry is not the op's, so it lands on the view line."""
    with perf_trace.op("save"):
        clock.advance(2)
    clock.advance(perf_trace.ARM_EXPIRY_S * 1000 + 1)
    perf_trace.repaint_cause("ants")
    _repaint(clock, 9)
    perf_trace.flush_idle()
    assert _lines() == [
        "perf op save: 2ms | untimed 2.0 | then paint none",
        "perf view: repaint: 1 calls, 9ms total (max 9.0), cause ants 1",
    ]


def test_the_next_op_or_drag_ends_an_arm(clock):
    with perf_trace.op("paste"):
        clock.advance(1)
    perf_trace.begin_drag("brush")
    assert _lines() == ["perf op paste: 1ms | untimed 1.0 | then paint none"]
    perf_trace.end_drag()
    with perf_trace.op("undo"):
        clock.advance(1)
    with perf_trace.op("redo"):
        clock.advance(1)
    assert _lines()[-1] == "perf op undo: 1ms | untimed 1.0 | then paint none"


def test_the_idle_flush_waits_for_a_live_arm_and_asks_again(clock, monkeypatch):
    calls = []
    monkeypatch.setattr(perf_trace, "_idle_scheduler", lambda: calls.append(1))
    with perf_trace.op("apply-invert"):
        clock.advance(2)
    before = len(calls)
    perf_trace.flush_idle()
    assert _lines() == [] and len(calls) == before + 1
    perf_trace.flush_idle(force=True)
    assert _lines() == ["perf op apply-invert: 2ms | untimed 2.0 | then paint none"]


def test_an_armed_paint_inside_a_viewport_event_carries_the_event_time(clock):
    with perf_trace.op("undo"):
        clock.advance(1)
    with perf_trace.viewport_paint():
        _repaint(clock, 10)
        clock.advance(5)
    perf_trace.flush_pending_op()
    assert _lines() == ["perf op undo: 1ms | untimed 1.0 | then paint 10ms, viewport 15.0ms"]
    perf_trace.flush_idle()
    assert len(_lines()) == 1, "the armed event is the op's, not the view line's"


def test_an_op_that_raises_leaves_nothing_open(clock):
    with pytest.raises(RuntimeError), perf_trace.op("open"):
        raise RuntimeError
    assert perf_trace._op_stack == [] and perf_trace._top_op is None


# --- repaints and the view line ---------------------------------------------


def test_a_nested_repaint_phase_prints_dotted_and_counts_once_toward_other(clock):
    """The fit-zoom case: the composite runs inside the minified paint."""
    with perf_trace.phase("repaint"):
        with perf_trace.repaint_phase("checkerboard"):
            clock.advance(1)
        with perf_trace.repaint_phase("minified"):
            with perf_trace.repaint_phase("composite"):
                clock.advance(6)
            clock.advance(2)
        clock.advance(3)
    perf_trace.flush_idle()
    assert _lines() == [
        "perf view: repaint: 1 calls, 12ms total (max 12.0) "
        "[checkerboard 1.0 x1; minified.composite 6.0 x1; minified 8.0 x1; other 3.0], "
        "cause other 1"
    ]


def test_a_repaint_phase_outside_a_repaint_is_null(clock):
    assert perf_trace.repaint_phase("composite") is perf_trace._NULL


def test_the_view_line_is_written_at_the_cap_when_quiet_never_comes(clock, monkeypatch):
    """Marching ants: a repaint every 125 ms keeps restarting the quiet timer,
    so only the cap writes a line."""
    restarts = []
    monkeypatch.setattr(perf_trace, "_idle_scheduler", lambda: restarts.append(1))
    ticks_in_cap = int(perf_trace.VIEW_CAP_S * 1000 / 125)
    for _ in range(ticks_in_cap):
        perf_trace.repaint_cause("ants")
        _repaint(clock, 1)
        clock.advance(124)
    assert _lines() == [], "inside the cap, the line waits"
    perf_trace.repaint_cause("ants")
    _repaint(clock, 1)
    assert _lines() == [
        f"perf view: repaint: {ticks_in_cap + 1} calls, {ticks_in_cap + 1}ms total (max 1.0), "
        f"cause ants {ticks_in_cap + 1}"
    ]
    assert len(restarts) == ticks_in_cap


def test_each_repaint_counts_under_the_first_cause_set_since_the_last(clock):
    perf_trace.repaint_cause("edit")
    perf_trace.repaint_cause("ants")
    _repaint(clock, 1)
    _repaint(clock, 1)
    perf_trace.repaint_cause("scroll")
    _repaint(clock, 1)
    perf_trace.flush_idle()
    assert _lines()[-1].endswith("cause edit 1, scroll 1, other 1")


def test_composites_and_gui_pool_runs_outside_an_op_go_to_the_view_line(clock):
    _repaint(clock, 2)
    perf_trace.composite_done("narrow", 20, 10)
    perf_trace.pool_run("render", 4, 2, 10, 16, 0.5)
    perf_trace.pool_run("render", 1, 1, 3, 3, 0)
    perf_trace.flush_idle()
    assert _lines() == [
        "perf view: repaint: 1 calls, 2ms total (max 2.0), composite: narrow 1 (20x10), "
        "pool render: 2 runs, 5 bands, busy 80%, wait 0.5 max, inline 1, cause other 1"
    ]


# --- threads -----------------------------------------------------------------


def test_off_the_gui_thread_the_gui_hooks_are_null_while_recording(clock):
    seen = []

    def worker():
        seen.extend([
            perf_trace.phase("tool"), perf_trace.span("step"), perf_trace.op("undo"),
            perf_trace.viewport_paint(), perf_trace.preview_gui("invert"),
            perf_trace.inner_phase("invalidate"),
        ])
        perf_trace.step()
        perf_trace.begin_drag("brush")

    _on_thread(worker)
    assert len(seen) == 6 and all(hook is perf_trace._NULL for hook in seen)
    assert perf_trace._drag_active is False and perf_trace._current_step == {}


def test_a_pool_run_from_another_thread_lands_on_the_next_gui_line(clock):
    """Drained as the op starts, so it is what came before the op, not the op's."""
    _on_thread(lambda: perf_trace.pool_run("kernel", 8, 2, 10, 15, 1.5))
    assert perf_trace.text() == "" and len(perf_trace._raw) == 1
    with perf_trace.op("apply-gaussian-blur"):
        _on_thread(lambda: perf_trace.pool_run("kernel", 2, 2, 4, 6, 0.0))
        clock.advance(10)
    perf_trace.flush_pending_op()
    assert _lines() == [
        "perf view: pool kernel: 1 runs, 8 bands, busy 75%, wait 1.5 max",
        "perf op apply-gaussian-blur: 10ms | untimed 10.0 | then paint none | "
        "pool kernel: 1 runs, 2 bands, busy 75%, wait 0.0 max",
    ]


def test_a_preview_session_line_takes_its_thread_reports(clock):
    perf_trace.preview_requested("gaussian-blur")
    clock.advance(5)
    perf_trace.preview_requested("gaussian-blur")
    perf_trace.preview_requested("gaussian-blur")

    def build():
        perf_trace.pool_run("kernel", 4, 2, 10, 20, 0.0)
        perf_trace.preview_built("gaussian-blur", 12, False)
        perf_trace.preview_built("gaussian-blur", 3, True)

    _on_thread(build)
    clock.advance(15)
    with perf_trace.preview_gui("gaussian-blur"):
        clock.advance(2)
    perf_trace.preview_shown("gaussian-blur")
    perf_trace.preview_shown("gaussian-blur")
    perf_trace.preview_session_end("gaussian-blur", join_ms=4)
    assert _lines() == [
        "perf preview gaussian-blur: 3 requests, 1 superseded, 1 cancelled, "
        "build 12.0ms mean (max 12.0), shown 22.0ms mean after request (max 22.0), "
        "gui 2.0ms mean, join on close 4.0ms | "
        "pool kernel: 1 runs, 4 bands, busy 100%, wait 0.0 max"
    ]


def test_preview_gui_with_no_session_open_is_null_and_opens_none(clock):
    """A build in flight when recording started answers no request; a session
    opened here would never write and would swallow later pool runs."""
    assert perf_trace.preview_gui("gaussian-blur") is perf_trace._NULL
    assert perf_trace._preview is None
    _on_thread(lambda: perf_trace.pool_run("kernel", 4, 2, 10, 20, 0.0))
    perf_trace.flush_idle()
    assert _lines() == ["perf view: pool kernel: 1 runs, 4 bands, busy 100%, wait 0.0 max"]


def test_an_env_line_from_another_thread_is_written_by_the_gui_thread(clock):
    written_on = []
    perf_trace.add_listener(lambda _line: written_on.append(threading.get_ident()))
    _on_thread(lambda: perf_trace.env([("defender_realtime", "off")]))
    assert perf_trace.text() == ""
    perf_trace.flush_pending_op()
    assert _lines() == ["perf env: defender_realtime off"]
    assert written_on == [threading.get_ident()]


# --- stalls ------------------------------------------------------------------


def test_a_stall_names_the_op_and_its_covering_phase_and_the_cpu_split(clock):
    with perf_trace.op("apply-smart-fill"):
        _timed_phase(clock, "run", 250)
        clock.advance(10)
    perf_trace.stall(300, 240, 290)
    assert _lines()[-1] == (
        "perf stall 300ms (in op apply-smart-fill: run; gui cpu 240 of 300, process cpu 290; "
        "covered 250 of 300: run 250)"
    )


def test_a_stall_outside_an_op_names_its_phase(clock):
    _timed_phase(clock, "invalidate", 200)
    perf_trace.stall(250)
    assert _lines()[-1] == "perf stall 250ms (in invalidate; covered 200 of 250: invalidate 200)"


def test_an_untimed_stall_during_a_drag_says_so(clock):
    perf_trace.begin_drag("brush")
    clock.advance(400)
    perf_trace.stall(300)
    assert _lines()[-1] == "perf stall 300ms (untimed, during a drag; covered 0 of 300)"


def test_an_untimed_stall_names_the_last_op(clock):
    with perf_trace.op("save"):
        clock.advance(1)
    clock.advance(500)
    perf_trace.stall(200)
    assert _lines()[-1] == "perf stall 200ms (untimed, last op save 500ms ago; covered 0 of 200)"


def test_the_covered_union_counts_a_nested_entry_once(clock):
    """The collection inside the phase is covered once: 30, not 38."""
    with perf_trace.phase("tool"):
        _collect(clock, 2, 8)
        clock.advance(22)
    clock.advance(170)
    perf_trace.stall(200)
    assert _lines()[-1] == (
        "perf stall 200ms (untimed, no op yet; gc gen2 8.0ms; "
        "covered 30 of 200: tool 30, gc gen2 8)"
    )


def test_a_window_longer_than_the_recent_buffer_prints_covered_as_a_floor(clock):
    for _ in range(600):
        _timed_phase(clock, "tool", 1)
    perf_trace.stall(700)
    assert _lines()[-1] == "perf stall 700ms (untimed, no op yet; covered >= 512 of 700: tool 512)"


def test_sub_phases_stay_out_of_the_stall_buffer(clock):
    """A drag's per-dab stamps would evict its earlier entries; the parent
    phase already covers their time."""
    with perf_trace.phase("tool"):
        for _ in range(1000):
            with perf_trace.sub_phase("tool", "stamp"):
                clock.advance(0.1)
    assert [entry[3] for entry in perf_trace._recent] == ["tool"]
    clock.advance(50)
    perf_trace.stall(190)
    assert _lines()[-1] == "perf stall 190ms (in tool; covered 100 of 190: tool 100)"


# --- gc ----------------------------------------------------------------------


def _collect(clock, generation: int, ms: float) -> None:
    """One collection as gc.callbacks would report it, under the fake clock."""
    perf_trace._on_gc("start", {"generation": generation})
    clock.advance(ms)
    perf_trace._on_gc("stop", {"generation": generation})


def test_a_gen2_collection_lands_on_the_open_ops_line(clock):
    _collect(clock, 2, 7)  # before the op: the view line's
    with perf_trace.op("undo"):
        with perf_trace.phase("history"):
            _collect(clock, 2, 40)
            clock.advance(5)
        _collect(clock, 0, 1)  # young and short: nowhere
    perf_trace.flush_pending_op()
    perf_trace.flush_idle()
    assert _lines() == [
        "perf view: gc gen2 7.0ms",
        "perf op undo: 46ms | history 45.0 untimed 1.0 | then paint none | gc gen2 40.0ms",
    ]


def test_the_gc_hook_installs_once_and_times_a_real_collection():
    perf_trace.enable(True)
    try:
        perf_trace.set_gc_hook(True)
        perf_trace.set_gc_hook(True)
        assert gc.callbacks.count(perf_trace._on_gc) == 1
        gc.collect()
        perf_trace.set_gc_hook(False)
        assert [item[3] for item in perf_trace._raw] == [2]
    finally:
        perf_trace.enable(False)


# --- the sink ----------------------------------------------------------------


def test_the_file_mirror_appends_each_entry(clock, tmp_path):
    path = tmp_path / "trace.txt"
    path.write_text("earlier run\n")
    perf_trace.set_file_mirror(path)
    perf_trace.mark("one")
    perf_trace.mark("two")
    lines = path.read_text().splitlines()
    assert lines[0] == "earlier run"
    assert [line.split("] ", 1)[1] for line in lines[1:]] == ["perf mark: one", "perf mark: two"]


def test_an_unwritable_mirror_records_one_off_line_and_does_not_raise(clock, tmp_path):
    seen = []
    perf_trace.add_listener(lambda line: seen.append(line.split("] ", 1)[1]))
    perf_trace.set_file_mirror(tmp_path / "missing" / "trace.txt")
    perf_trace.mark("one")
    perf_trace.mark("two")
    lines = _lines()
    assert lines[0] == "perf mark: one"
    assert lines[1].startswith("perf trace: file mirror off (") and "trace.txt" in lines[1]
    assert lines[2:] == ["perf mark: two"]
    assert seen == lines, "the dialog sees the entries in the ring's order"


def test_a_raising_listener_is_removed_and_noted_once(clock):
    seen = []

    def broken(_line):
        raise ValueError("boom")

    perf_trace.add_listener(broken)
    perf_trace.add_listener(seen.append)
    perf_trace.mark("one")
    perf_trace.mark("two")
    assert _lines() == [
        "perf mark: one", "perf trace: listener removed (ValueError: boom)", "perf mark: two"
    ]
    assert len(seen) == 3 and seen[0].endswith("perf mark: one")


def test_a_mark_writes_what_was_pending_first(clock):
    with perf_trace.op("open"):
        clock.advance(3)
    perf_trace.mark("now blurring")
    assert _lines() == [
        "perf op open: 3ms | untimed 3.0 | then paint none", "perf mark: now blurring"
    ]


def test_the_ring_is_bounded_and_clear_empties_it(clock):
    for i in range(perf_trace.RING_MAX_ENTRIES + 3):
        perf_trace.mark(str(i))
    entries = perf_trace.entries()
    assert len(entries) == perf_trace.RING_MAX_ENTRIES and entries[0][1] == "perf mark: 3"
    perf_trace.clear()
    assert perf_trace.entries() == [] and perf_trace.text() == ""


def _imports(module) -> list[str]:
    tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
    names = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names += [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            names.append(node.module or "")
    return names


def test_the_recorder_imports_nothing_from_daubed_but_its_line_formatting():
    """Any layer may call it, `core/` included, so it must sit below them all."""
    from daubed import perf_trace_lines

    for module, allowed in ((perf_trace, {"daubed.perf_trace_lines"}), (perf_trace_lines, set())):
        names = _imports(module)
        assert names
        assert not [
            name for name in names
            if name.split(".")[0] in ("daubed", "PyQt5") and name not in allowed
        ], module.__name__
