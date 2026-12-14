"""Stroke smoothing: a centred moving average over a pointer path's arc.

At 100% zoom mouse events arrive on whole pixels, so a slow diagonal reaches
a stroke tool as a staircase, and dabs placed between pixels along it follow
the same steps. `PathSmoother` sits between the events and the dab walk and
hands back the path averaged over a window of arc length either side of each
point.

**Centred rather than causal.** Measured on a slope-0.3 line drawn as whole
pixel events, a centred window of half-width 4 px leaves about a third of the
centreline wobble a causal exponential average or a "lazy string" of the same
reach leaves, for a similar corner cost (a right angle cut by about 1.4 px).
A causal filter's lag is also a bias: it pulls a curve inward, where the
centred mean shrinks a radius-30 circle by under 0.01 px.

**The price is lag.** A point is emitted only once the raw path reaches `w`
past it, so the painted stroke trails the pointer by the window's half-width
while dragging. `finish` flushes that tail at release, its window shrinking
symmetrically so the stroke ends exactly at the last pointer position, the
same way it starts exactly at the press.

**The window's width is the caller's, in the path's own units.** The Brush
asks in screen pixels, since what this removes (the mouse's whole-pixel steps
and hand jitter) is screen-sized, and converts to image pixels by the zoom.

**Event splits do not move a sample.** The raw path is resampled every
`sample` units of arc measured from the press, so a gesture's samples, and
which of them are emitted (every `thin`-th by index from the press: one per
unit of arc, or per quarter of the window when that is shorter), do not depend
on where the events happened to split it.

Pure numpy, no Qt: the stroke machinery is tested headless.
"""

from __future__ import annotations

import math

import numpy as np

_EMPTY = np.empty((0, 2), dtype=np.float64)


class PathSmoother:
    """Centred moving average over a polyline fed one event at a time."""

    def __init__(self, half_width: float, sample: float = 1 / 8) -> None:
        if half_width < 0 or sample <= 0:
            raise ValueError("half_width must be >= 0 and sample > 0")
        self.half_width = half_width
        self.sample = sample
        #: Half-window in samples, and the emission stride in samples: one
        #: point per unit of arc, or per half the half-width when that is
        #: shorter, so a narrow window (high zoom) is not cut by the stride.
        self._m = int(round(half_width / sample))
        self._thin = max(1, min(int(round(1 / sample)), int(half_width / (2 * sample))))
        self._started = False
        self._spent = False

    @property
    def spent(self) -> bool:
        """True once `finish` has run, until `reset`."""
        return self._spent

    @property
    def buffered(self) -> int:
        """Raw samples held, for the bound test."""
        return len(self._xs)

    def start(self, x: float, y: float) -> np.ndarray:
        """Begin at the press `(x, y)`, which is the first point emitted."""
        self._xs = np.array([x], dtype=np.float64)
        self._ys = np.array([y], dtype=np.float64)
        self._base = 0  # global index of _xs[0]
        self._count = 1  # samples taken so far (global indices 0.._count-1)
        self._arc = 0.0  # arc length at the last raw point
        self._raw = (x, y)
        self._next = self._thin  # next global index to emit
        self._last_emitted = 0
        self._started = True
        self._spent = False
        return np.array([[x, y]], dtype=np.float64)

    def reset(self, x: float, y: float) -> np.ndarray:
        """Drop everything pending and start again at `(x, y)`."""
        return self.start(x, y)

    def feed(self, x: float, y: float) -> np.ndarray:
        """Extend the raw path to `(x, y)` and return the smoothed points,
        shape `(k, 2)`, whose windows are now complete."""
        self._check_live()
        self._extend(x, y)
        last = self._count - 1
        stop = last - self._m  # emit indices <= stop
        return self._emit(stop, last, final=False)

    def finish(self) -> np.ndarray:
        """The pending tail, its window shrinking to the last raw point, then
        that point itself. The smoother is spent afterwards."""
        self._check_live()
        self._spent = True
        rx, ry = self._raw
        last = self._count - 1
        # The last raw point usually sits between samples; it closes the path
        # as one more, shorter-spaced sample.
        if self._arc - last * self.sample > 1e-9:
            self._append(np.array([rx]), np.array([ry]))
            last += 1
        tail = self._emit(last - 1, last, final=True)
        if self._last_emitted != last:
            tail = np.vstack([tail, [[rx, ry]]])
            self._last_emitted = last
        return tail

    # ------------------------------------------------------------------

    def _check_live(self) -> None:
        if not self._started:
            raise RuntimeError("PathSmoother used before start()")
        if self._spent:
            raise RuntimeError("PathSmoother used after finish() without reset()")

    def _append(self, xs: np.ndarray, ys: np.ndarray) -> None:
        self._xs = np.concatenate([self._xs, xs])
        self._ys = np.concatenate([self._ys, ys])
        self._count += len(xs)

    def _extend(self, x: float, y: float) -> None:
        """Resample the segment from the last raw point to `(x, y)` at every
        multiple of `sample` of arc since the press."""
        lx, ly = self._raw
        dx, dy = x - lx, y - ly
        length = math.hypot(dx, dy)
        self._raw = (x, y)
        if not length:
            return
        start = self._arc
        end = start + length
        self._arc = end
        first = self._count  # global index of the next sample
        last = int(math.floor(end / self.sample + 1e-9))
        if last < first:
            return
        t = np.arange(first, last + 1, dtype=np.float64) * self.sample - start
        t = np.clip(t, 0.0, length)
        self._append(lx + dx / length * t, ly + dy / length * t)

    def _emit(self, stop: int, last: int, final: bool) -> np.ndarray:
        """Window means at global indices `_next, _next + thin, ...` up to
        `stop`, the window at index `i` being `min(m, i)` samples either side,
        and also `last - i` when `final`."""
        if stop < self._next:
            return _EMPTY
        idx = np.arange(self._next, stop + 1, self._thin)
        half = np.minimum(self._m, idx)
        if final:
            half = np.minimum(half, last - idx)
        local = idx - self._base
        px = np.concatenate([[0.0], np.cumsum(self._xs)])
        py = np.concatenate([[0.0], np.cumsum(self._ys)])
        lo, hi = local - half, local + half + 1
        n = (2 * half + 1).astype(np.float64)
        out = np.column_stack([(px[hi] - px[lo]) / n, (py[hi] - py[lo]) / n])
        self._last_emitted = int(idx[-1])
        self._next = int(idx[-1]) + self._thin
        self._trim()
        return out

    def _trim(self) -> None:
        """Keep only the samples a later window can still reach."""
        # Never past the samples held: a stride wider than the window would
        # otherwise move the base beyond them and misindex every later one.
        keep_from = min(max(0, self._next - self._m), self._count)
        drop = keep_from - self._base
        if drop > 0:
            self._xs = self._xs[drop:]
            self._ys = self._ys[drop:]
            self._base = keep_from
