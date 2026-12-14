"""The Text tool's typing buffer: the wording, a caret, a selection, and the
undo steps typing makes. Pure Python, no Qt and no numpy, so every editing
rule is testable without a widget, as the rest of `tools/` is.

**The canvas translates keys into `TextEdit` values and the tool applies
them here.** Nothing in this module knows which key did what: Ctrl+Left on
one platform and Alt+Left on another both arrive as a word move, because the
canvas asks `QKeyEvent.matches` rather than reading modifiers itself.

**Undo coalesces runs**, the way a text field does: consecutive inserts are
one step and consecutive deletes another, so typing "abc" undoes in one
press. Anything else ends the run first: a caret move, a switch between
inserting and deleting, a paste or a cut (each its own step), or an undo.
A step is a whole snapshot (text, caret, selection), which at the length a
sprite's label runs to is cheaper than any diff bookkeeping.

**Indices are positions between characters**, 0 to `len(text)`, and a
newline is an ordinary character: the line structure is derived from the
text whenever it is needed, never stored beside it.
"""

from __future__ import annotations

from dataclasses import dataclass

#: `TextEdit.kind` values.
INSERT = "insert"
BACKSPACE = "backspace"
DELETE = "delete"
MOVE = "move"
SELECT_ALL = "select_all"
CUT = "cut"
#: Changes nothing in the buffer: the tool hands the selected text to the
#: clipboard callback it is given, as it does for a cut.
COPY = "copy"

#: `TextEdit.unit` values. `LINE` is Home/End (the edge of the caret's
#: line), `DOCUMENT` Ctrl+Home/End, `VERTICAL` Up/Down, which only the
#: tool can resolve, since it needs the laid-out caret positions. The tool
#: resolves `LINE` too (`line_edge`), since a wrapped line is shorter than
#: the hard line `TextBuffer.move` knows.
CHAR = "char"
WORD = "word"
LINE = "line"
DOCUMENT = "document"
VERTICAL = "vertical"


@dataclass(frozen=True)
class TextEdit:
    """One editing action the canvas sends the tool. `text` is what an
    insert inserts (`paste` makes it its own undo step); `direction` is -1
    or +1; `extend` keeps the selection anchor where it is (Shift held)."""

    kind: str
    text: str = ""
    unit: str = CHAR
    direction: int = 1
    extend: bool = False
    paste: bool = False


@dataclass(frozen=True)
class TextCaret:
    """What the canvas draws for the typing caret, in image coordinates:
    a vertical line at `x` from `top` down `height` pixels, and the
    selection as `(x, y, w, h)` rectangles, one per selected line."""

    x: float
    top: float
    height: float
    selection: tuple[tuple[float, float, float, float], ...] = ()


@dataclass(frozen=True)
class _State:
    text: str
    caret: int
    anchor: int | None


def _is_space(ch: str) -> bool:
    return ch.isspace()


def line_bounds(text: str, index: int) -> tuple[int, int]:
    """Start and end index of the line holding `index` (end before its newline)."""
    start = text.rfind("\n", 0, index) + 1
    end = text.find("\n", index)
    return start, len(text) if end < 0 else end


def word_boundary(text: str, index: int, direction: int) -> int:
    """Where a word move from `index` lands: rightwards past the rest of
    this word and the space after it (the next word's start), leftwards past
    any space and then the word before it (that word's start)."""
    if direction > 0:
        i = index
        while i < len(text) and not _is_space(text[i]):
            i += 1
        while i < len(text) and _is_space(text[i]):
            i += 1
        return i
    i = index
    while i > 0 and _is_space(text[i - 1]):
        i -= 1
    while i > 0 and not _is_space(text[i - 1]):
        i -= 1
    return i


def word_at(text: str, index: int) -> tuple[int, int]:
    """The word (or the run of space) a double-click at `index` selects."""
    if not text:
        return 0, 0
    probe = min(index, len(text) - 1)
    kind = _is_space(text[probe])
    start = probe
    while start > 0 and _is_space(text[start - 1]) == kind and text[start - 1] != "\n":
        start -= 1
    end = probe
    while end < len(text) and _is_space(text[end]) == kind and text[end] != "\n":
        end += 1
    return start, end


def _line_of(lines, index: int) -> int:
    """Which of `lines` (`text_render.CaretLine`s, in order) holds `index`."""
    found = 0
    for number, line in enumerate(lines):
        if line.start <= index:
            found = number
    return found


def _nearest(xs, x: float) -> int:
    return min(range(len(xs)), key=lambda col: (abs(xs[col] - x), col))


def index_at(lines, x: float, y: float) -> int:
    """The caret index nearest the point `(x, y)`, in the stops' own
    coordinates: the line whose box holds `y` (the lower one where two
    overlap, the nearest one outside them all), then the nearest stop by x."""
    number = 0
    for candidate, line in enumerate(lines):
        if y >= line.top:
            number = candidate
    line = lines[number]
    return line.start + _nearest(line.xs, x)


def vertical_target(lines, index: int, direction: int) -> int:
    """Where Up (-1) or Down (+1) takes the caret from `index`: the stop
    nearest its x on the neighbouring line, or the text's start or end from
    the first or last line, as a text field does."""
    number = _line_of(lines, index)
    line = lines[number]
    x = line.xs[index - line.start]
    target = number + direction
    if target < 0:
        return 0
    if target >= len(lines):
        return lines[-1].start + len(lines[-1].xs) - 1
    return lines[target].start + _nearest(lines[target].xs, x)


def line_edge(lines, index: int, direction: int) -> int:
    """Where Home (-1) or End (+1) takes the caret from `index`: the start or
    end of its laid-out line, which a wrap makes shorter than its hard line."""
    line = lines[_line_of(lines, index)]
    return line.start + (len(line.xs) - 1 if direction > 0 else 0)


def caret_box(lines, index: int) -> tuple[float, int, int]:
    """`(x, top, height)` of the caret at `index`, in the stops' coordinates."""
    line = lines[_line_of(lines, index)]
    return line.xs[index - line.start], line.top, line.height


def selection_boxes(lines, start: int, end: int) -> tuple[tuple[float, float, float, float], ...]:
    """`(x, y, w, h)` per line the selection `start..end` covers; a selected
    newline shows as a sliver past its line's end, as text fields show it."""
    boxes = []
    for line in lines:
        first, last = line.start, line.start + len(line.xs) - 1
        lo, hi = max(start, first), min(end, last)
        newline = end > last and start <= last and line is not lines[-1]
        if hi < lo or (hi == lo and not newline):
            continue
        left = line.xs[lo - first]
        right = line.xs[hi - first] + (2 if newline else 0)
        boxes.append((left, line.top, right - left, line.height))
    return tuple(boxes)


class TextBuffer:
    """The wording being typed, its caret, its selection and its undo steps."""

    def __init__(self, text: str = "") -> None:
        self.text = text
        self.caret = len(text)
        #: The selection's fixed end, or None with nothing selected.
        self.anchor: int | None = None
        self._undo: list[_State] = []
        self._redo: list[_State] = []
        #: The kind of the coalescing run still open, or None.
        self._run: str | None = None

    # Queries

    def selection(self) -> tuple[int, int] | None:
        """`(start, end)` of the selection, None when nothing is selected."""
        if self.anchor is None or self.anchor == self.caret:
            return None
        return min(self.anchor, self.caret), max(self.anchor, self.caret)

    def selected_text(self) -> str:
        span = self.selection()
        return "" if span is None else self.text[span[0] : span[1]]

    @property
    def can_undo(self) -> bool:
        return bool(self._undo)

    @property
    def can_redo(self) -> bool:
        return bool(self._redo)

    @property
    def undo_text(self) -> str | None:
        """The wording an `undo` would put back, None with no step to undo."""
        return self._undo[-1].text if self._undo else None

    # Editing

    def apply(self, edit: TextEdit) -> bool:
        """Apply `edit`; whether anything (text, caret or selection) changed.
        A `VERTICAL` move is not resolvable here and changes nothing."""
        before = (self.text, self.caret, self.anchor)
        if edit.kind == INSERT:
            self.insert(edit.text, paste=edit.paste)
        elif edit.kind == BACKSPACE:
            self._erase(-1, edit.unit)
        elif edit.kind == DELETE:
            self._erase(1, edit.unit)
        elif edit.kind == CUT:
            self.cut()
        elif edit.kind == SELECT_ALL:
            self.select(0, len(self.text))
        elif edit.kind == MOVE:
            self.move(edit.unit, edit.direction, extend=edit.extend)
        return (self.text, self.caret, self.anchor) != before

    def insert(self, text: str, *, paste: bool = False) -> None:
        """Replace the selection (if any) with `text`, caret after it."""
        if not text and self.selection() is None:
            return
        self._record("paste" if paste else INSERT)
        self._replace_selection(text)
        if paste:
            self._run = None

    def cut(self) -> str:
        """Remove the selection as its own undo step and return it."""
        cut = self.selected_text()
        if cut:
            self._record(CUT)
            self._replace_selection("")
            self._run = None
        return cut

    def _erase(self, direction: int, unit: str) -> None:
        if self.selection() is not None:
            self._record(DELETE)
            self._replace_selection("")
            return
        if unit == WORD:
            target = word_boundary(self.text, self.caret, direction)
        else:
            target = self.caret + direction
        target = max(0, min(target, len(self.text)))
        if target == self.caret:
            return
        self._record(DELETE)
        start, end = sorted((self.caret, target))
        self.text = self.text[:start] + self.text[end:]
        self.caret = start
        self.anchor = None

    def _replace_selection(self, text: str) -> None:
        span = self.selection() or (self.caret, self.caret)
        self.text = self.text[: span[0]] + text + self.text[span[1] :]
        self.caret = span[0] + len(text)
        self.anchor = None

    # Caret and selection

    def move(self, unit: str, direction: int, *, extend: bool = False) -> None:
        """Move the caret by `unit`. Without `extend`, a char move with a
        selection collapses it to the side moved towards, as text fields do."""
        span = self.selection()
        if unit == CHAR and span is not None and not extend:
            self.set_caret(span[1] if direction > 0 else span[0])
            return
        if unit == CHAR:
            target = self.caret + direction
        elif unit == WORD:
            target = word_boundary(self.text, self.caret, direction)
        elif unit == LINE:
            start, end = line_bounds(self.text, self.caret)
            target = end if direction > 0 else start
        elif unit == DOCUMENT:
            target = len(self.text) if direction > 0 else 0
        else:
            return
        self.set_caret(target, extend=extend)

    def set_caret(self, index: int, *, extend: bool = False) -> None:
        """Put the caret at `index` (clamped); `extend` keeps the anchor,
        starting a selection at the old caret if there was none."""
        index = max(0, min(index, len(self.text)))
        if extend:
            if self.anchor is None:
                self.anchor = self.caret
        else:
            self.anchor = None
        self.caret = index
        self._run = None

    def select(self, start: int, end: int) -> None:
        """Select `start..end`, caret at `end`."""
        self.anchor = max(0, min(start, len(self.text)))
        self.caret = max(0, min(end, len(self.text)))
        self._run = None

    # Undo

    def _snapshot(self) -> _State:
        return _State(self.text, self.caret, self.anchor)

    def _restore(self, state: _State) -> None:
        self.text, self.caret, self.anchor = state.text, state.caret, state.anchor

    def _record(self, kind: str) -> None:
        """Open a new undo step unless `kind` continues the open run."""
        if kind != self._run or kind in ("paste", CUT):
            self._undo.append(self._snapshot())
        self._run = kind
        self._redo.clear()

    def undo(self) -> bool:
        if not self._undo:
            return False
        self._redo.append(self._snapshot())
        self._restore(self._undo.pop())
        self._run = None
        return True

    def redo(self) -> bool:
        if not self._redo:
            return False
        self._undo.append(self._snapshot())
        self._restore(self._redo.pop())
        self._run = None
        return True


__all__ = [
    "BACKSPACE",
    "CHAR",
    "COPY",
    "CUT",
    "DELETE",
    "DOCUMENT",
    "INSERT",
    "LINE",
    "MOVE",
    "SELECT_ALL",
    "VERTICAL",
    "WORD",
    "TextBuffer",
    "TextCaret",
    "TextEdit",
    "caret_box",
    "index_at",
    "line_bounds",
    "line_edge",
    "selection_boxes",
    "vertical_target",
    "word_at",
    "word_boundary",
]
