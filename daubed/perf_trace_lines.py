"""The perf trace's per-line aggregates and their text.

`perf_trace` records and routes; each class here holds what one line will
print (an op run, a preview session, the composites, pool runs and gen-2
collections owed to a line) and formats it. `perf_trace`'s docstring is the
reference for what each line means. Qt-free and importing nothing from
`daubed`, for the same reason as the recorder.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class GcAgg:
    count: int = 0
    ms: float = 0.0
    max: float = 0.0

    def add(self, ms: float) -> None:
        self.count += 1
        self.ms += ms
        self.max = max(self.max, ms)

    def merge(self, other: GcAgg) -> None:
        self.count += other.count
        self.ms += other.ms
        self.max = max(self.max, other.max)

    def text(self) -> str | None:
        if not self.count:
            return None
        if self.count == 1:
            return f"gc gen2 {self.ms:.1f}ms"
        return f"gc gen2 {self.ms:.1f}ms x{self.count} (max {self.max:.1f})"


@dataclass
class CompositeAgg:
    count: int = 0
    pixels: int = 0
    bands: int = 0
    size: tuple[int, int] = (0, 0)

    def merge(self, other: CompositeAgg) -> None:
        self.count += other.count
        self.pixels += other.pixels
        self.bands += other.bands
        self.size = other.size

    def text(self, kind: str) -> str:
        detail = (
            f"{self.size[0]}x{self.size[1]}" if self.count == 1
            else f"{self.pixels / 1e6:.2f} Mpx"
        )
        if self.bands > self.count:
            detail += f", {self.bands} bands"
        return f"{kind} {self.count} ({detail})"


@dataclass
class PoolAgg:
    """One pool's runs. `busy` is the bands' summed time over wall x workers,
    pooled runs only; a run with one worker is `inline`."""

    runs: int = 0
    inline: int = 0
    bands: int = 0
    busy_ms: float = 0.0
    capacity_ms: float = 0.0
    wait_max: float = 0.0
    # The caller's per-band callbacks (a progress report), outside `busy`.
    on_done_ms: float = 0.0

    def add(self, bands: int, workers: int, wall_ms: float, busy_ms: float, wait_ms: float,
            on_done_ms: float = 0.0) -> None:
        self.runs += 1
        self.bands += bands
        self.on_done_ms += on_done_ms
        if workers <= 1:
            self.inline += 1
            return
        self.busy_ms += busy_ms
        self.capacity_ms += wall_ms * workers
        self.wait_max = max(self.wait_max, wait_ms)

    def merge(self, other: PoolAgg) -> None:
        self.runs += other.runs
        self.inline += other.inline
        self.bands += other.bands
        self.busy_ms += other.busy_ms
        self.capacity_ms += other.capacity_ms
        self.wait_max = max(self.wait_max, other.wait_max)
        self.on_done_ms += other.on_done_ms

    def text(self, name: str) -> str:
        text = f"pool {name}: {self.runs} runs, {self.bands} bands"
        if self.runs > self.inline:
            busy = 100 * self.busy_ms / self.capacity_ms if self.capacity_ms else 0.0
            text += f", busy {busy:.0f}%, wait {self.wait_max:.1f} max"
        if self.inline:
            text += ", inline" if self.inline == self.runs else f", inline {self.inline}"
        if self.on_done_ms:
            text += f", on_done {self.on_done_ms:.1f}"
        return text


@dataclass
class Extras:
    """Composites, pool runs, gen-2 collections, notes and counts owed to one line."""

    gc: GcAgg = field(default_factory=GcAgg)
    composites: dict[str, CompositeAgg] = field(default_factory=dict)
    pools: dict[str, PoolAgg] = field(default_factory=dict)
    # Free text (an open's format and size), each distinct note once.
    notes: list[str] = field(default_factory=list)
    # Named event counts (a save's replace retries), printed only when non-zero.
    counts: dict[str, int] = field(default_factory=dict)

    def add_note(self, text: str) -> None:
        if text not in self.notes:
            self.notes.append(text)

    def add_count(self, name: str, n: int) -> None:
        self.counts[name] = self.counts.get(name, 0) + n

    def add_composite(self, kind: str, width: int, height: int, bands: int) -> None:
        agg = self.composites.setdefault(kind, CompositeAgg())
        agg.count += 1
        agg.pixels += width * height
        agg.bands += bands
        agg.size = (width, height)

    def add_pool(self, pool: str, *figures) -> None:
        self.pools.setdefault(pool, PoolAgg()).add(*figures)

    def merge(self, other: Extras) -> None:
        self.gc.merge(other.gc)
        for kind, agg in other.composites.items():
            self.composites.setdefault(kind, CompositeAgg()).merge(agg)
        for name, agg in other.pools.items():
            self.pools.setdefault(name, PoolAgg()).merge(agg)
        for text in other.notes:
            self.add_note(text)
        for name, n in other.counts.items():
            self.add_count(name, n)

    def parts(self) -> list[str]:
        parts = list(self.notes)
        parts.extend(f"{name} {n}" for name, n in self.counts.items() if n)
        if self.composites:
            kinds = ", ".join(agg.text(kind) for kind, agg in self.composites.items())
            parts.append(f"composite: {kinds}")
        parts.extend(agg.text(name) for name, agg in self.pools.items())
        gc_text = self.gc.text()
        if gc_text:
            parts.append(gc_text)
        return parts


# Fixed order for the view line's causes; any other name follows these.
CAUSE_ORDER = ("ants", "edit", "preview", "scroll", "other")


@dataclass
class PaintAgg:
    """Repaints and whole viewport paint events in one line's window. The two
    overlap and never add: a viewport event contains the canvas repaint."""

    repaints: list[float] = field(default_factory=list)
    # Dotted repaint_phase() name -> [calls, ms].
    phases: dict[str, list] = field(default_factory=dict)
    top_ms: float = 0.0
    viewport: list[float] = field(default_factory=list)
    causes: dict[str, int] = field(default_factory=dict)

    def any(self) -> bool:
        return bool(self.repaints or self.viewport)

    def merge(self, other: PaintAgg) -> None:
        self.repaints.extend(other.repaints)
        for name, (calls, ms) in other.phases.items():
            agg = self.phases.setdefault(name, [0, 0.0])
            agg[0] += calls
            agg[1] += ms
        self.top_ms += other.top_ms
        self.viewport.extend(other.viewport)

    def split_text(self) -> str:
        """` [name ms xcalls; ...; other X]`, or "" with no repaint phase.
        `other` leaves out only the outermost phases: a nested one is inside
        its parent's time already."""
        if not self.phases:
            return ""
        parts = [f"{name} {ms:.1f} x{calls}" for name, (calls, ms) in self.phases.items()]
        parts.append(f"other {max(0.0, sum(self.repaints) - self.top_ms):.1f}")
        return f" [{'; '.join(parts)}]"

    def text(self) -> str:
        parts = []
        r = self.repaints
        if r:
            parts.append(
                f"repaint: {len(r)} calls, {sum(r):.0f}ms total (max {max(r):.1f})"
                f"{self.split_text()}"
            )
        v = self.viewport
        if v:
            parts.append(
                f"viewport paint: {len(v)} events, {sum(v):.0f}ms total (max {max(v):.1f})"
            )
        return ", ".join(parts)

    def cause_text(self) -> str | None:
        if not self.causes:
            return None
        names = [c for c in CAUSE_ORDER if c in self.causes]
        names += [c for c in self.causes if c not in CAUSE_ORDER]
        return "cause " + ", ".join(f"{name} {self.causes[name]}" for name in names)


class Arm:
    """An op's claim on the next repaint (`then paint`)."""

    __slots__ = ("at", "awaiting_viewport", "extras", "paint")

    def __init__(self, at: float) -> None:
        self.at = at
        self.paint: PaintAgg | None = None
        self.extras = Extras()
        self.awaiting_viewport = False


def _mean_max(values: list[float]) -> str:
    return f"{sum(values) / len(values):.1f}ms mean (max {max(values):.1f})"


class PendingOp:
    """One `perf op` line not yet written: a run of same-label ops, each with
    the paint its arm claimed (or none)."""

    __slots__ = ("extras", "label", "phases", "then_extras", "then_none", "then_paint",
                 "then_viewport", "totals")

    def __init__(self, label: str) -> None:
        self.label = label
        self.totals: list[float] = []
        self.phases: dict[str, float] = {}
        self.extras = Extras()
        self.then_paint = PaintAgg()
        self.then_extras = Extras()
        self.then_viewport: list[float] = []
        self.then_none = 0

    def add(self, phases: dict[str, float], extras: Extras, total_ms: float) -> None:
        self.totals.append(total_ms)
        for name, ms in phases.items():
            self.phases[name] = self.phases.get(name, 0.0) + ms
        self.extras.merge(extras)

    def add_then(self, arm: Arm | None, viewport_ms: float | None) -> None:
        if arm is None or arm.paint is None:
            self.then_none += 1
            return
        self.then_paint.merge(arm.paint)
        self.then_extras.merge(arm.extras)
        if viewport_ms is not None:
            self.then_viewport.append(viewport_ms)

    def _then_text(self) -> str | None:
        ms = self.then_paint.repaints
        if not ms:
            if not self.then_none:
                return None
            return "then paint none" + (f" x{self.then_none}" if self.then_none > 1 else "")
        if len(ms) == 1:
            text = f"then paint {ms[0]:.0f}ms"
        else:
            text = f"then paint {_mean_max(ms)} x{len(ms)}"
        text += self.then_paint.split_text()
        if self.then_viewport:
            v = self.then_viewport
            text += f", viewport {sum(v) / len(v):.1f}ms"
        if self.then_none:
            text += f", none {self.then_none}"
        parts = self.then_extras.parts()
        if parts:
            text += f" ({'; '.join(parts)})"
        return text

    def line(self, sub_phases: set[str]) -> str:
        """The line. `sub_phases` print like phases but stay out of `untimed`."""
        n = len(self.totals)
        total = sum(self.totals)
        if n == 1:
            head = f"perf op {self.label}: {total:.0f}ms"
        else:
            head = (f"perf op {self.label} x{n}: {total:.0f}ms total, {total / n:.1f}ms mean "
                    f"(max {max(self.totals):.1f})")
        timed = sum(ms for name, ms in self.phases.items() if name not in sub_phases)
        phases = [f"{name} {ms / n:.1f}" for name, ms in self.phases.items()]
        phases.append(f"untimed {max(0.0, total - timed) / n:.1f}")
        parts = [head, " ".join(phases)]
        then = self._then_text()
        if then:
            parts.append(then)
        parts.extend(self.extras.parts())
        return " | ".join(parts)


@dataclass
class PreviewSession:
    """One preview session, from its first request to its removal."""

    key: str
    requests: int = 0
    cancelled: int = 0
    builds: list[float] = field(default_factory=list)
    shown: list[float] = field(default_factory=list)
    gui: list[float] = field(default_factory=list)
    waiting_since: float | None = None
    extras: Extras = field(default_factory=Extras)

    def line(self, label: str, join_ms: float | None) -> str:
        """`superseded` is the requests that never reported a build."""
        reported = len(self.builds) + self.cancelled
        parts = [
            f"{self.requests} requests",
            f"{max(0, self.requests - reported)} superseded",
            f"{self.cancelled} cancelled",
        ]
        if self.builds:
            parts.append(f"build {_mean_max(self.builds)}")
        if self.shown:
            s = self.shown
            parts.append(f"shown {sum(s) / len(s):.1f}ms mean after request (max {max(s):.1f})")
        if self.gui:
            parts.append(f"gui {sum(self.gui) / len(self.gui):.1f}ms mean")
        if join_ms is not None:
            parts.append(f"join on close {join_ms:.1f}ms")
        head = f"perf preview {label}: {', '.join(parts)}"
        return " | ".join([head, *self.extras.parts()])


def covered_text(intervals: list[tuple[float, float]], by_name: dict[str, float],
                 late_ms: float, truncated: bool) -> str:
    """`covered X of Y` plus the top 3 names by ms. X is the union of the
    intervals (seconds), so nested entries count once; `truncated` prints
    `covered >= X`."""
    covered = 0.0
    run_start = run_end = None
    for start, end in sorted(intervals):
        if run_end is None or start > run_end:
            if run_end is not None:
                covered += run_end - run_start
            run_start, run_end = start, end
        else:
            run_end = max(run_end, end)
    if run_end is not None:
        covered += run_end - run_start
    text = f"covered {'>= ' if truncated else ''}{covered * 1000:.0f} of {late_ms:.0f}"
    # Rounded so float noise from the window clip can't reorder a tie.
    top = sorted(by_name.items(), key=lambda item: -round(item[1], 3))[:3]
    if top:
        text += ": " + ", ".join(f"{name} {ms:.0f}" for name, ms in top)
    return text
