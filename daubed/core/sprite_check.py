"""Sprite Check: likely mistakes in one layer, each with a one-step Fix where
the fix is mechanical.

Read-only and Qt-free. `check` reads a layer and returns a `Report`;
`fix_patch` turns chosen findings into one pixel patch, which the window
commits through `commands.commit_pixel_rects` like any other edit. Nothing
here writes to a document.

**Which layer.** One layer, whole: under Frame View that is the frame on
show, and it is the layer a Fix writes to. The composite would merge
frames-as-layers into a picture nobody draws, and the selection is ignored
because "apart from the sprite" needs the whole layer. A selected layer group
is not checked (`check` with no layer index answers "Select a layer to check
it"); a hidden layer is, and its headline says so.

**Opaque and shown colour.** A pixel is opaque when its alpha is above 0; on
an indexed layer that is the palette entry's alpha, per-index alpha being
authoritative, and an index past the palette's end counts as transparent.
Rules compare colours *as shown*: on indexed, an entry's RGBA, so duplicate
entries count as one colour, and every alpha-0 pixel is the same
"transparent" whatever its RGB or index. A Fix still writes a real value:
on indexed the index some named neighbour pixel already holds, never a value
looked up by colour, since a Doom palette's transparent index (usually
247, which repeats the black at index 0) can duplicate an opaque colour.

**The rules**, in `RULES` order:

- `stray`: 8-connected opaque pieces of `STRAY_MAX` px or fewer while some
  piece is at least `STRAY_RATIO` times bigger. More than `STRAY_LIST_MAX`
  of them gives one summary row instead (spatter, sparks and gib frames are
  made of deliberate specks), with no findings, so no marks and no Fix all.
  Fix: clear to the layer's transparent value (indexed: the palette's lowest
  alpha-0 entry; none means no Fix).
- `pinholes`: 4-connected transparent pieces of `HOLE_MAX` px or fewer whose
  8-connected surround `HOLE_SURROUND` px wide is entirely opaque and inside
  the layer. Fix: every hole pixel takes the shown colour strictly most
  common among the opaque pixels 8-adjacent to the hole, written as the
  value of the first such pixel in row order; a tie gives no Fix.
- `semi_transparent`: alpha strictly between 0 and 255, one finding per
  8-connected piece. No Fix: Alpha Threshold is the tool for it.
- `orphans` (flat-colour art only): opaque, all eight neighbours inside the
  layer and opaque, none of them the same shown colour. Fix: the shown colour
  strictly most common among the eight, written as the value of the first
  such neighbour in row order; a tie gives no Fix.
- `doubled_corners` (flat-colour art only): an opaque pixel P of colour c
  with exactly two 4-neighbours of c, one horizontal (at h) and one vertical
  (at v); neither P+h+v nor P-h-v is c, so removing P keeps the line
  8-connected and P is no junction; and at least one arm turns at once (P+2h
  or P+2v is not c), which keeps a box's square corners out. Candidates are
  found vectorised and walked in row order, each one taken counting as gone
  for the rest, so every listed corner can be fixed together: on a 1:1
  staircase drawn with doubles every second corner is listed, and fixing
  them all leaves a clean diagonal. Fix: P takes the value of P-h, when P-h
  and P-v have the same shown colour and neither is a taken corner.

**The flat-colour gate.** The last two rules describe a craft style, not
mistakes, on art shaded pixel by pixel, where the orphan rule fires on nearly
every sprite. They run only when the share of opaque pixels having a
4-neighbour of the same shown colour is `FLAT_MIN` or more, which only
flat-colour art reaches; otherwise their results read "skipped".

**Too many is a cap, not a flood.** A `RuleResult` keeps every finding, for
the canvas marks and for Fix all, and the list shows the first `LIST_CAP`
(`RuleResult.listed`) plus `RuleResult.more_line`.

**Staleness.** A `Report` records the document, the layer's uid and
`revision` and the palette it read colours through; `Report.is_current`
says whether a Fix built from it may still be written.

**The user's switches are a value diff**, the arrangement of
`tools/defaults.py`: `prune_switches` drops every entry equal to its rule's
`default_on` and is called by the writer, so a later build changing a
default reaches everyone who never touched it. Unknown ids are kept, since
rules added later will bring their own; `read_switches` reads a malformed
stored value as `{}`.
"""

from __future__ import annotations

import heapq
import weakref
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum

import numpy as np

from daubed.core.components import label_runs
from daubed.core.geometry import Rect
from daubed.core.layer import PixelKind
from daubed.core.layer_tree import active_group, effectively_visible
from daubed.core.progress import NULL_PROGRESS, Progress, check_cancelled

#: A stray piece has this many pixels or fewer...
STRAY_MAX = 3
#: ...while some piece is at least this many times bigger.
STRAY_RATIO = 10
#: More stray pieces than this reads as deliberate spatter: one summary row.
STRAY_LIST_MAX = 5
#: A pinhole has this many pixels or fewer.
HOLE_MAX = 4
#: Width of the all-opaque surround a pinhole needs, which must fit in the layer.
HOLE_SURROUND = 2
#: Share of opaque pixels touching their own shown colour for the craft rules to run.
FLAT_MIN = 0.80
#: Rows listed per rule; the rest are counted in `RuleResult.more_line`.
LIST_CAP = 200

#: Largest layer, in pixels, the dock checks by itself after an edit.
#:
#: Measured 2026-12-13 on a busy machine (load average 7 to 11, so these run
#: slow), all five rules, best of several runs: a 128x128 sprite
#: 0.6 ms, or 1.4 ms tiled with planted mistakes; a 4096x4096 flat line-art
#: layer that passes the flat-colour gate 1.05 s (62 ns a pixel, 48,000
#: doubled corners), and the same size tiled with a small sprite's four planted
#: mistakes 1.3 s (80 ns a pixel), the doubled-corner walk and the label
#: passes leading. Near linear in area, so 50 ms is about 600,000 pixels at
#: the worse rate; at this value the worst case measured 38 ms median. A
#: fresh benchmark on a busy machine runs slow: re-measure on a quiet one
#: before raising it. Over it, the dock says "Out of date" and offers Check
#: Now under a progress dialog with Cancel.
AUTO_CHECK_PIXELS = 524_288

SKIPPED_NOTE = "skipped: this layer is shaded pixel by pixel"
NO_LAYER_HEADLINE = "Select a layer to check it"
NO_DOCUMENT_HEADLINE = "No image open"
_THRESHOLD_TIP = "Alpha Threshold makes each pixel fully opaque or fully transparent."

# (dx, dy) of the eight neighbours, in row order.
_N8 = ((-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1))


class Severity(Enum):
    WARNING = "Warning"
    INFO = "Info"


@dataclass(frozen=True, eq=False)
class Finding:
    """One likely mistake.

    `pixels` is a read-only int32 `(n, 2)` array of `(x, y)` in row order and
    `rect` its bounding box, which is what a canvas mark outlines. `fix` is
    the one value a Fix writes to every one of `pixels` (an int index on an
    indexed layer, an `(r, g, b, a)` tuple on truecolour), or None when this
    finding has no Fix, in which case `tip` says why or what to do instead.
    """

    rule: str
    severity: Severity
    message: str
    rect: Rect
    pixels: np.ndarray
    fix: int | tuple[int, int, int, int] | None
    tip: str = ""

    @property
    def fixable(self) -> bool:
        return self.fix is not None


@dataclass(frozen=True, eq=False)
class RuleResult:
    """What one rule found.

    `findings` holds every finding, listed or not. `total` is how many the
    rule counted: `len(findings)`, except on a summary row (`is_summary`),
    which has no findings and counts its pieces in `total`, with `note` as
    the row's text. `skipped` means the flat-colour gate stopped the rule
    (`note` then says so); `enabled` False means the user switched it off.
    """

    rule: str
    label: str
    severity: Severity
    findings: tuple[Finding, ...] = ()
    total: int = 0
    note: str = ""
    skipped: bool = False
    enabled: bool = True

    @property
    def is_summary(self) -> bool:
        return not self.findings and self.total > 0

    @property
    def listed(self) -> tuple[Finding, ...]:
        return self.findings[:LIST_CAP]

    @property
    def unlisted(self) -> int:
        return max(0, len(self.findings) - LIST_CAP)

    @property
    def more_line(self) -> str:
        """The row closing a capped list, or "" when nothing is held back."""
        return f"...and {self.unlisted} more" if self.unlisted else ""

    @property
    def fixable(self) -> tuple[Finding, ...]:
        """What Fix all reaches: every finding with a Fix, listed or not."""
        return tuple(f for f in self.findings if f.fix is not None)


@dataclass(frozen=True, eq=False)
class Report:
    """One check of one layer, or a reason none ran.

    With no document, or with a layer group selected, `layer_uid` is None,
    `results` is empty and `headline` is the whole message.
    """

    document_id: int | None
    layer_uid: int | None
    revision: int | None
    layer_name: str
    results: tuple[RuleResult, ...]
    headline: str
    palette: object = None
    _document: Callable[[], object] | None = field(default=None, repr=False)
    _layer: Callable[[], object] | None = field(default=None, repr=False)

    @property
    def checked(self) -> bool:
        return self.layer_uid is not None

    @property
    def finding_count(self) -> int:
        return sum(len(r.findings) for r in self.results)

    def result(self, rule_id: str) -> RuleResult | None:
        return next((r for r in self.results if r.rule == rule_id), None)

    def layer_index(self, document) -> int | None:
        """Where the checked layer sits in `document` now, or None."""
        if document is None or self.layer_uid is None:
            return None
        return document.layer_index_by_uid(self.layer_uid)

    def is_current(self, document) -> bool:
        """Whether this report still describes `document`'s layer exactly, so
        a Fix built from it may be written.

        Same document object, same layer object with the same uid and
        revision, and an equal palette (an indexed layer's shown colours
        change with its palette while its revision does not).
        """
        if document is None or not self.checked or self._document is None:
            return False
        if self._document() is not document:
            return False
        index = self.layer_index(document)
        if index is None:
            return False
        layer = document.layers[index]
        if self._layer is None or self._layer() is not layer or layer.revision != self.revision:
            return False
        return document.palette == self.palette


@dataclass(frozen=True, eq=False)
class _Planes:
    """A layer read once for every rule."""

    key: np.ndarray  # uint32 shown colour; 0 is "transparent", never a real colour
    alpha: np.ndarray  # uint8
    opaque: np.ndarray  # bool
    values: np.ndarray  # the layer's own pixels, which a Fix copies from
    indexed: bool
    clear: int | tuple[int, int, int, int] | None  # the value a stray Fix writes


def _uint32(rgba) -> int:
    """`rgba` bytes as the native uint32 the shown-colour keys use."""
    return int(np.array(rgba, dtype=np.uint8).view(np.uint32)[0])


# Alpha-0 RGBA is never a key (every transparent pixel keys as 0), so these never match one.
_OUTSIDE = _uint32((1, 0, 0, 0))
_GONE = _uint32((2, 0, 0, 0))


def _planes(document, layer) -> _Planes:
    pixels = layer.pixels
    if layer.kind is PixelKind.INDEX8:
        if document.palette is None:
            raise ValueError("an indexed layer needs its palette to be checked")
        lut = document.palette.lut_straight  # (256, 4), zero past the palette's end
        alpha_lut = lut[:, 3]
        key_lut = np.where(alpha_lut > 0, np.ascontiguousarray(lut).view(np.uint32)[:, 0], 0)
        alpha = alpha_lut[pixels]
        key = key_lut.astype(np.uint32)[pixels]
        clear = document.palette.transparent_index
        indexed = True
    else:
        alpha = pixels[:, :, 3]
        key = np.ascontiguousarray(pixels).view(np.uint32)[:, :, 0]
        key = np.where(alpha > 0, key, np.uint32(0))
        clear = (0, 0, 0, 0)
        indexed = False
    return _Planes(key, alpha, alpha > 0, pixels, indexed, clear)


def _value_at(planes: _Planes, y: int, x: int):
    v = planes.values[y, x]
    return int(v) if planes.indexed else tuple(int(c) for c in v)


def _pieces(mask: np.ndarray, labels: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """`(ys, xs)` of each labelled piece under `mask`, each in row order, the
    pieces ordered by their first pixel."""
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return []
    lab = labels[ys, xs]
    order = np.argsort(lab, kind="stable")
    cuts = np.flatnonzero(lab[order][1:] != lab[order][:-1]) + 1
    groups = sorted(np.split(order, cuts), key=lambda g: int(g[0]))
    return [(ys[g], xs[g]) for g in groups]


def _finding(rule: Rule, ys, xs, message: str, fix, tip: str = "") -> Finding:
    pixels = np.empty((len(xs), 2), dtype=np.int32)
    pixels[:, 0] = xs
    pixels[:, 1] = ys
    pixels.setflags(write=False)
    if len(xs) == 1:
        rect = Rect(int(xs[0]), int(ys[0]), 1, 1)
    else:
        rect = Rect.from_bounds(int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
    tip = "" if fix is not None else tip
    return Finding(rule.id, rule.severity, message, rect, pixels, fix, tip)


def _px(n: int) -> str:
    return f"{n} pixel" if n == 1 else f"{n} pixels"


def _component_labels(mask: np.ndarray, *, diagonal: bool):
    """`(labels, roots, areas)`: each masked cell's component root (-1
    elsewhere), `label_runs`' roots, and each root's area (0 for non-roots)."""
    ids, roots, areas = label_runs(mask, diagonal=diagonal)
    labels = np.full(mask.shape, -1, dtype=np.int32)
    labels[mask] = roots[ids[mask]]
    return labels, roots, areas


def _winner(keys: Sequence[int]) -> int | None:
    """Position of the first key of the strictly most common one, or None on a tie."""
    counts: dict[int, int] = {}
    for k in keys:
        counts[k] = counts.get(k, 0) + 1
    best = max(counts.values())
    if sum(1 for c in counts.values() if c == best) != 1:
        return None
    return next(i for i, k in enumerate(keys) if counts[k] == best)


# The rules. Each returns `(findings, total, note)`.


def _run_stray(rule: Rule, planes: _Planes):
    labels, roots, areas = _component_labels(planes.opaque, diagonal=True)
    if roots.size == 0:
        return (), 0, ""
    is_root = roots == np.arange(roots.size)
    small = is_root & (areas > 0) & (areas <= STRAY_MAX) & (areas.max() >= STRAY_RATIO * areas)
    count = int(small.sum())
    if count > STRAY_LIST_MAX:
        return (), count, f"{count} small pieces, which looks deliberate (spatter or sparks)"
    if count == 0:
        return (), 0, ""
    mask = planes.opaque & small[np.maximum(labels, 0)]
    tip = "The palette has no see-through entry to clear these to."
    findings = tuple(
        _finding(rule, ys, xs, f"{_px(ys.size)} at {xs[0]}, {ys[0]}, apart from the sprite",
                 planes.clear, tip)
        for ys, xs in _pieces(mask, labels)
    )
    return findings, len(findings), ""


def _run_pinholes(rule: Rule, planes: _Planes):
    h, w = planes.key.shape
    m = HOLE_SURROUND
    clear = ~planes.opaque
    labels, roots, areas = _component_labels(clear, diagonal=False)
    if roots.size == 0 or h < 2 * m + 1 or w < 2 * m + 1:
        return (), 0, ""
    small = (roots == np.arange(roots.size)) & (areas > 0) & (areas <= HOLE_MAX)
    ys, xs = np.nonzero(clear & small[np.maximum(labels, 0)])
    lab = labels[ys, xs]
    bad = np.zeros(roots.size, dtype=bool)
    # A hole whose surround would leave the layer is not surrounded.
    bad[lab[(ys < m) | (ys >= h - m) | (xs < m) | (xs >= w - m)]] = True
    keep = ~bad[lab]
    ys, xs, lab = ys[keep], xs[keep], lab[keep]
    # One window gather over every candidate pixel: the surround holds only opaque
    # pixels and the hole itself.
    ok = np.ones(ys.size, dtype=bool)
    for dy in range(-m, m + 1):
        for dx in range(-m, m + 1):
            near = labels[ys + dy, xs + dx]
            ok &= (near == -1) | (near == lab)
    bad[lab[~ok]] = True
    mask = np.zeros_like(clear)
    good = ~bad[lab]
    mask[ys[good], xs[good]] = True
    findings = []
    for hy, hx in _pieces(mask, labels):
        check_cancelled()
        hole = set(zip(hy.tolist(), hx.tolist()))
        ring = sorted({
            (y + dy, x + dx) for y, x in hole for dx, dy in _N8 if (y + dy, x + dx) not in hole
        })
        first = _winner([int(planes.key[y, x]) for y, x in ring])
        fix = None if first is None else _value_at(planes, *ring[first])
        n = hy.size
        noun = "see-through pixel" if n == 1 else "see-through pixels"
        findings.append(_finding(
            rule, hy, hx, f"{n} {noun} at {hx[0]}, {hy[0]} inside the sprite", fix,
            "No one colour surrounds it most, so there is nothing to fill it with.",
        ))
    return tuple(findings), len(findings), ""


def _run_semi(rule: Rule, planes: _Planes):
    partial = planes.opaque & (planes.alpha < 255)
    if not partial.any():
        return (), 0, ""
    labels, _roots, _areas = _component_labels(partial, diagonal=True)
    tip = (
        "These pixels use palette entries with partial alpha. " + _THRESHOLD_TIP
        if planes.indexed else _THRESHOLD_TIP
    )
    findings = []
    for ys, xs in _pieces(partial, labels):
        noun = "semi-transparent pixel" if ys.size == 1 else "semi-transparent pixels"
        message = f"{ys.size} {noun} at {xs[0]}, {ys[0]}"
        findings.append(_finding(rule, ys, xs, message, None, tip))
    findings = tuple(findings)
    return findings, len(findings), ""


def flatness(key: np.ndarray, opaque: np.ndarray) -> float:
    """Share of `opaque` pixels with at least one 4-neighbour of the same
    `key` (shown colour); 1.0 for a layer with no opaque pixel."""
    same = np.zeros(key.shape, dtype=bool)
    across = key[:, 1:] == key[:, :-1]
    same[:, 1:] |= across
    same[:, :-1] |= across
    down = key[1:] == key[:-1]
    same[1:] |= down
    same[:-1] |= down
    n = int(opaque.sum())
    return float((same & opaque).sum() / n) if n else 1.0


def _run_orphans(rule: Rule, planes: _Planes):
    key = planes.key
    h, w = key.shape
    if h < 3 or w < 3:
        return (), 0, ""
    centre = key[1:-1, 1:-1]
    hit = planes.opaque[1:-1, 1:-1].copy()
    for dx, dy in _N8:
        near = key[1 + dy:h - 1 + dy, 1 + dx:w - 1 + dx]
        hit &= (near != 0) & (near != centre)
    ys, xs = np.nonzero(hit)
    if ys.size == 0:
        return (), 0, ""
    ys, xs = ys + 1, xs + 1
    dxs = np.array([d[0] for d in _N8])
    dys = np.array([d[1] for d in _N8])
    near = key[ys[:, None] + dys, xs[:, None] + dxs]  # (n, 8), row order
    counts = (near[:, :, None] == near[:, None, :]).sum(axis=2)
    best = counts.max(axis=1)
    at_best = counts == best[:, None]
    # Exactly `best` neighbours share the top count only when one colour holds it.
    unique = at_best.sum(axis=1) == best
    first = at_best.argmax(axis=1)
    tip = "No one colour wins among its neighbours, so there is nothing to change it to."
    findings = []
    winners = zip(
        ys.tolist(), xs.tolist(), unique.tolist(), dys[first].tolist(), dxs[first].tolist()
    )
    for i, (y, x, won, dy, dx) in enumerate(winners):
        if i % 4096 == 0:
            check_cancelled()
        fix = _value_at(planes, y + dy, x + dx) if won else None
        findings.append(_finding(
            rule, [y], [x], f"Pixel at {x}, {y} matches none of its neighbours", fix, tip,
        ))
    return tuple(findings), len(findings), ""


def _corner_candidates(key: np.ndarray, opaque: np.ndarray):
    """Row-major `(ys, xs, qualifies)` of every pixel with one horizontal and
    one vertical same-colour 4-neighbour and no other, `qualifies` being the
    whole doubled-corner test against the untouched layer."""
    h, w = key.shape
    pad = np.pad(key, 2, constant_values=_OUTSIDE)

    def shifted(dy, dx):
        return pad[2 + dy:2 + dy + h, 2 + dx:2 + dx + w]

    n, s = shifted(-1, 0) == key, shifted(1, 0) == key
    west, east = shifted(0, -1) == key, shifted(0, 1) == key
    cand = opaque & (n ^ s) & (west ^ east)
    ys, xs = np.nonzero(cand)
    c = key[ys, xs]
    hx = np.where(east[ys, xs], 1, -1)
    vy = np.where(s[ys, xs], 1, -1)

    def at(dy, dx):
        return pad[ys + 2 + dy, xs + 2 + dx]

    ok = (at(vy, hx) != c) & (at(-vy, -hx) != c) & ~((at(0, 2 * hx) == c) & (at(2 * vy, 0) == c))
    return pad, ys, xs, hx, vy, ok


# Positions whose doubled-corner test reads a pixel, as offsets after it in row order.
_READERS_AFTER = ((0, 1), (0, 2), (1, -1), (1, 0), (1, 1), (2, 0))


def _run_doubled_corners(rule: Rule, planes: _Planes):
    key, opaque = planes.key, planes.opaque
    h, w = key.shape
    pad, cys, cxs, chx, cvy, cok = _corner_candidates(key, opaque)
    taken: dict[tuple[int, int], tuple[int, int]] = {}

    def at(y, x):
        return _GONE if (y, x) in taken else int(pad[y + 2, x + 2])

    def qualifies(y, x):
        """The doubled-corner test against the layer with `taken` gone: `(h, v)` or None."""
        c = at(y, x)
        if c in (0, _GONE, _OUTSIDE):
            return None
        north, south = at(y - 1, x) == c, at(y + 1, x) == c
        west, east = at(y, x - 1) == c, at(y, x + 1) == c
        if north == south or west == east:
            return None
        hx, vy = (1 if east else -1), (1 if south else -1)
        if at(y + vy, x + hx) == c or at(y - vy, x - hx) == c:
            return None
        if at(y, x + 2 * hx) == c and at(y + 2 * vy, x) == c:
            return None
        return hx, vy

    # Walk in row order. A pixel is re-tested only once a taken corner sits where its test reads.
    verdicts = {}
    queue = []
    candidates = zip(cys.tolist(), cxs.tolist(), chx.tolist(), cvy.tolist(), cok.tolist())
    for y, x, hx, vy, ok in candidates:
        if ok:
            verdicts[(y, x)] = (hx, vy)
            queue.append((y, x))
    heapq.heapify(queue)
    queued = set(queue)
    dirty: set[tuple[int, int]] = set()
    steps = 0
    while queue:
        steps += 1
        if steps % 4096 == 0:
            check_cancelled()
        pos = heapq.heappop(queue)
        found = qualifies(*pos) if pos in dirty else verdicts.get(pos)
        if found is None:
            continue
        taken[pos] = found
        y, x = pos
        colour = int(pad[y + 2, x + 2])
        for dy, dx in _READERS_AFTER:
            reader = (y + dy, x + dx)
            # Every comparison in a test is against the tested pixel's own colour.
            if int(pad[reader[0] + 2, reader[1] + 2]) == colour:
                dirty.add(reader)
                if reader not in queued:
                    queued.add(reader)
                    heapq.heappush(queue, reader)

    findings = []
    for (y, x), (hx, vy) in sorted(taken.items()):
        side, top = (y, x - hx), (y - vy, x)
        fix = None
        if not (0 <= side[1] < w and 0 <= top[0] < h):
            tip = "It sits at the edge of the layer, so there is no outer side to fill it from."
        elif side in taken or top in taken:
            tip = "Another listed corner touches it: fix that one first, then check again."
        elif key[side] != key[top]:
            tip = "Its outer sides differ, so there is no one colour to fill it with."
        else:
            tip = ""
            fix = _value_at(planes, *side)
        findings.append(_finding(
            rule, [y], [x], f"Corner at {x}, {y} doubles a 1-pixel line", fix, tip,
        ))
    return tuple(findings), len(findings), ""



@dataclass(frozen=True)
class Rule:
    """One check. `fix` says what its Fix does, or is None for a rule with no
    Fix; `flat_only` puts it behind the flat-colour gate."""

    id: str
    label: str
    severity: Severity
    run: Callable[[Rule, _Planes], tuple]
    fix: str | None
    default_on: bool = True
    flat_only: bool = False


RULES: tuple[Rule, ...] = (
    Rule("stray", "Stray pixels", Severity.WARNING, _run_stray, "Clear to transparent"),
    Rule("pinholes", "Pinholes", Severity.WARNING, _run_pinholes,
         "Fill with the surround's colour"),
    Rule("semi_transparent", "Semi-transparent pixels", Severity.INFO, _run_semi, None),
    Rule("orphans", "Orphan pixels", Severity.INFO, _run_orphans,
         "Take the neighbours' colour", flat_only=True),
    Rule("doubled_corners", "Doubled corners", Severity.INFO, _run_doubled_corners,
         "Take the outer sides' colour", flat_only=True),
)

RULES_BY_ID: dict[str, Rule] = {rule.id: rule for rule in RULES}


def rule_enabled(rule: Rule, switches: Mapping[str, bool] | None) -> bool:
    value = (switches or {}).get(rule.id)
    return value if isinstance(value, bool) else rule.default_on


def prune_switches(switches: Mapping[str, bool]) -> dict[str, bool]:
    """`switches` without the entries equal to their rule's default. Unknown
    ids are kept as they are."""
    return {
        rule_id: on for rule_id, on in switches.items()
        if rule_id not in RULES_BY_ID or on != RULES_BY_ID[rule_id].default_on
    }


def read_switches(stored) -> dict[str, bool]:
    """A stored switch map, or `{}` when it is not a map of id to bool."""
    if not isinstance(stored, Mapping):
        return {}
    if not all(isinstance(k, str) and isinstance(v, bool) for k, v in stored.items()):
        return {}
    return dict(stored)


def fix_description(rule_id: str, count: int) -> str:
    """The history item's text: "Fix Pinholes" for one finding, "Fix 3 Pinholes" for more."""
    title = RULES_BY_ID[rule_id].label.title() if rule_id in RULES_BY_ID else rule_id
    return f"Fix {title}" if count == 1 else f"Fix {count} {title}"



def _headline(name: str, hidden: bool, results: Sequence[RuleResult]) -> str:
    where = f'Layer "{name}"' + (" (hidden)" if hidden else "")
    count = sum(len(r.findings) for r in results)
    text = "no findings" if count == 0 else f"{count} finding" + ("" if count == 1 else "s")
    # A spatter row holds no findings, so it is named or the headline would read clean.
    notes = sum(1 for r in results if r.is_summary)
    if notes:
        text += f", {notes} note" + ("" if notes == 1 else "s")
    return f"{where}: {text}"


def check(
    document,
    layer_index: int | None = None,
    enabled: Mapping[str, bool] | None = None,
    progress: Progress = NULL_PROGRESS,
) -> Report:
    """Check one layer with every rule the user's switches leave on.

    `enabled` is the stored switch map (`read_switches`); a rule it does not
    name runs if its `default_on` says so. A switched-off rule still gets a
    `RuleResult`, with `enabled` False and nothing found, so the dock can
    show its row. `layer_index` None means the layer the user has selected: with a layer
    group selected that is no layer, and the report says "Select a layer to
    check it". `document` None gives "No image open". Either way the report
    has no results and `checked` is False.
    """
    if document is None:
        return Report(None, None, None, "", (), NO_DOCUMENT_HEADLINE)
    if layer_index is None:
        if active_group(document) is not None:
            return Report(id(document), None, None, "", (), NO_LAYER_HEADLINE,
                          document.palette, weakref.ref(document))
        layer_index = document.active_index
    document.check_index(layer_index)
    layer = document.layers[layer_index]
    revision = layer.revision
    planes = _planes(document, layer)
    flat = None
    results = []
    on = [rule for rule in RULES if rule_enabled(rule, enabled)]
    done = 0
    for rule in RULES:
        if rule not in on:
            results.append(RuleResult(rule.id, rule.label, rule.severity, enabled=False))
            continue
        progress.report(done, len(on), rule.label)
        check_cancelled()
        done += 1
        if rule.flat_only:
            if flat is None:
                flat = flatness(planes.key, planes.opaque)
            if flat < FLAT_MIN:
                results.append(RuleResult(rule.id, rule.label, rule.severity,
                                          note=SKIPPED_NOTE, skipped=True))
                continue
        findings, total, note = rule.run(rule, planes)
        results.append(RuleResult(rule.id, rule.label, rule.severity, findings, total, note))
    progress.report(len(on), len(on), "")
    hidden = not effectively_visible(document, layer)
    return Report(
        id(document), layer.uid, revision, layer.name, tuple(results),
        _headline(layer.name, hidden, results), document.palette,
        weakref.ref(document), weakref.ref(layer),
    )


def fix_patch(document, layer_index: int, findings: Sequence[Finding]):
    """`(rect, pixels)`: one patch over the bounding box of what the fixable
    `findings` change, every other pixel in it as it is, ready for
    `commands.commit_pixel_rects`; or None when none of them has a Fix.

    Every fix value was chosen at check time, so callers confirm
    `Report.is_current` first.
    """
    fixing = [f for f in findings if f.fix is not None]
    if not fixing:
        return None
    layer = document.layers[layer_index]
    xs = np.concatenate([f.pixels[:, 0] for f in fixing])
    ys = np.concatenate([f.pixels[:, 1] for f in fixing])
    rect = Rect.from_bounds(int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
    patch = layer.pixels[rect.slices()].copy()
    for f in fixing:
        patch[f.pixels[:, 1] - rect.y, f.pixels[:, 0] - rect.x] = f.fix
    return rect, patch


__all__ = [
    "AUTO_CHECK_PIXELS",
    "FLAT_MIN",
    "HOLE_MAX",
    "HOLE_SURROUND",
    "LIST_CAP",
    "NO_DOCUMENT_HEADLINE",
    "NO_LAYER_HEADLINE",
    "RULES",
    "RULES_BY_ID",
    "SKIPPED_NOTE",
    "STRAY_LIST_MAX",
    "STRAY_MAX",
    "STRAY_RATIO",
    "Finding",
    "Report",
    "Rule",
    "RuleResult",
    "Severity",
    "check",
    "fix_description",
    "fix_patch",
    "flatness",
    "prune_switches",
    "read_switches",
    "rule_enabled",
]
