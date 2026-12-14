"""ZDoom-family `Translation` strings, parsed and built into an index table.

The text a modder writes in DECORATE, for example
`"112:127=96:111", "128:143=[255,0,0]:[64,0,0]"`, is a list of clauses, each
`start:end=` followed by one of:

- `pal1:pal2`, an index range;
- `[r,g,b]:[r,g,b]`, a colour range;
- `%[r,g,b]:[r,g,b]`, a desaturated range (factors 0 to 2);
- `#[r,g,b]`, a colourisation (UZDoom only);
- `@amount[r,g,b]`, a tint by a percentage (UZDoom only).

**What is accepted is what gets pasted.** Quoted or bare clauses, with or
without a leading `Translation` keyword, separated by commas outside
brackets, with `//` and `/* */` comments and one trailing `;` dropped.
Integers are read the way the engines' scanner reads them: `0x` is hex and a
leading `0` is octal, so `010` is 8. A quoted string holding two clauses is
refused, since the engines apply only the first clause of each string and
silently ignore the rest. A named standard translation (`Ice`) or a numbered
one names a table the engine builds itself, so it is refused with a reason,
and so is anything else that does not parse, naming the clause and its text.

**Each engine's arithmetic, transcribed.** Later clauses override earlier
ones per index, starting from the identity, and every colour clause reads the
document's original palette, never the table built so far, as both engines
read their base colours. Colours are matched to an index the way both engines'
colour matcher does it: squared RGB distance over indices 1 to 254, the first
minimum winning.

- UZDoom (`palettecontainer.cpp`): the index range steps a double and
  rounds halves away from zero; the colour range steps doubles and
  truncates; colourisation and tint cover `start <= i < end`, and tint is
  single-precision.
- Zandronum (`r_translate.cpp`): both ranges step in 16.16 fixed point,
  the step a C division that truncates toward zero, and take the integer
  part. Its DECORATE parser has no `#` or `@` clause.
- Desaturation is the same in both.

**Deliberate deviations.** The engines renumber through their own palette
remap (which moves the transparent colour to index 0); a document's indices
are literal, so this does not. An index past the document's palette, an RGB
component outside 0 to 255 and a tint outside 0 to 100 percent are refused
rather than wrapped the way the engines' byte conversions would wrap them.

Qt-free, like the rest of `core/`.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

import numpy as np

from daubed.core.palette import LUT_SIZE, Palette

#: The engines whose arithmetic is offered, in the order a picker lists them.
ENGINES = (("zandronum", "Zandronum"), ("uzdoom", "UZDoom"))

#: Indices the engines' colour matcher never picks.
_NEVER_PICKED = frozenset({0, 255})

_FRACBITS = 16

_INT = r"([+-]?(?:0[xX][0-9a-fA-F]+|\d+))"
_NUM = r"([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)"
_TRIPLE_INT = rf"\[\s*{_INT}\s*,\s*{_INT}\s*,\s*{_INT}\s*\]"
_TRIPLE_NUM = rf"\[\s*{_NUM}\s*,\s*{_NUM}\s*,\s*{_NUM}\s*\]"

_HEAD = re.compile(rf"^{_INT}\s*:\s*{_INT}\s*=\s*(.*)$", re.S)
_FORMS = {
    "index": (re.compile(rf"^{_INT}\s*:\s*{_INT}$"), "pal1:pal2"),
    "colour": (re.compile(rf"^{_TRIPLE_INT}\s*:\s*{_TRIPLE_INT}$"), "[r,g,b]:[r,g,b]"),
    "desaturate": (re.compile(rf"^%\s*{_TRIPLE_NUM}\s*:\s*{_TRIPLE_NUM}$"), "%[r,g,b]:[r,g,b]"),
    "colourise": (re.compile(rf"^#\s*{_TRIPLE_INT}$"), "#[r,g,b]"),
    "tint": (re.compile(rf"^@\s*{_INT}\s*{_TRIPLE_INT}$"), "@amount[r,g,b]"),
}
_UZDOOM_ONLY = ("colourise", "tint")


class TranslationError(ValueError):
    """A translation that cannot be used. `clause` is its 1-based number,
    or 0 when the fault is in the text as a whole."""

    def __init__(self, clause: int, fragment: str, reason: str) -> None:
        self.clause = clause
        self.fragment = fragment
        self.reason = reason
        where = f"Clause {clause} ({fragment})" if clause else "The translation"
        super().__init__(f"{where}: {reason}")


@dataclass(frozen=True)
class Clause:
    """One parsed clause: `kind` names its form, `values` its numbers in the
    order written (`pal1, pal2`, six colour components, six factors, three
    components, or the tint amount then three components)."""

    kind: str
    start: int
    end: int
    values: tuple
    text: str


def _strip_keyword(text: str) -> str:
    stripped = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    stripped = re.sub(r"//[^\n]*", "", stripped).strip()
    if stripped.endswith(";"):
        stripped = stripped[:-1].rstrip()
    match = re.match(r"(?i)^translation\b\s*", stripped)
    return stripped[match.end():] if match else stripped


def _c_int(text: str) -> int | None:
    """`text` read as the engines' `strtol(text, 0)` reads it, or None for a
    leading-zero number with an 8 or 9 in it, which is no octal number."""
    sign = -1 if text[:1] == "-" else 1
    digits = text.lstrip("+-")
    if digits[:2].lower() == "0x":
        return sign * int(digits, 16)
    if len(digits) > 1 and digits[0] == "0":
        return sign * int(digits, 8) if set(digits) <= set("01234567") else None
    return sign * int(digits)


def split_clauses(text: str) -> tuple[str, ...]:
    """The clauses of `text` with quotes, comments and the keyword removed,
    split on commas outside brackets. Raises `TranslationError` for
    unbalanced quotes or brackets, an empty clause, or a quoted string
    holding more than one clause."""
    body = _strip_keyword(text)
    if body.count('"') % 2:
        raise TranslationError(0, body, "a quote is not closed")
    for quoted in re.findall(r'"([^"]*)"', body):
        if re.sub(r"\[[^\]]*\]", "", quoted).count(","):
            raise TranslationError(
                0, quoted,
                f'"{quoted}" holds more than one clause; the engines apply only '
                "the first clause of a quoted string, so quote each clause on its own",
            )
    pieces, depth, current = [], 0, []
    for char in body:
        if char == "[":
            depth += 1
        elif char == "]":
            depth -= 1
            if depth < 0:
                raise TranslationError(0, body, "a ] has no matching [")
        if char == "," and depth == 0:
            pieces.append("".join(current))
            current = []
        elif char != '"':
            current.append(char)
    if depth:
        raise TranslationError(0, body, "a [ is not closed")
    pieces.append("".join(current))
    pieces = [piece.strip() for piece in pieces]
    if pieces == [""]:
        raise TranslationError(0, "", "type at least one clause, such as 112:127=96:111")
    for number, piece in enumerate(pieces, start=1):
        if not piece:
            raise TranslationError(number, "", "the clause is empty (two commas in a row?)")
    return tuple(pieces)


def parse(text: str, engine: str = "zandronum", palette_size: int = LUT_SIZE) -> tuple[Clause, ...]:
    """`text` as clauses for `engine`, every index checked against a palette
    of `palette_size` entries. Raises `TranslationError`."""
    if engine not in dict(ENGINES):
        raise ValueError(f"engine is one of {[key for key, _ in ENGINES]}, not {engine!r}")
    pieces = split_clauses(text)
    if len(pieces) == 1 and re.fullmatch(r"[+-]?\d+", pieces[0]):
        raise TranslationError(
            1, pieces[0],
            "a numbered standard translation is a table the engine builds itself; "
            "write its ranges instead",
        )
    if len(pieces) == 1 and re.fullmatch(r"[A-Za-z_]\w*", pieces[0]):
        raise TranslationError(
            1, pieces[0],
            "a named standard translation is a table the engine builds itself; "
            "write its ranges instead",
        )
    return tuple(
        _clause(number, piece, engine, palette_size)
        for number, piece in enumerate(pieces, start=1)
    )


def _clause(number: int, text: str, engine: str, palette_size: int) -> Clause:
    def fail(reason):
        raise TranslationError(number, text, reason)

    def integer(written):
        value = _c_int(written)
        if value is None:
            fail(f"{written} starts with 0, which the engines read as octal, and has an 8 or 9")
        return value

    head = _HEAD.match(text)
    if head is None:
        fail("a clause starts start:end= with two palette indices, as in 112:127=96:111")
    start, end, rest = integer(head.group(1)), integer(head.group(2)), head.group(3).strip()
    lead = rest[:1]
    kind = {"[": "colour", "%": "desaturate", "#": "colourise", "@": "tint"}.get(lead, "index")
    if kind in _UZDOOM_ONLY and engine == "zandronum":
        fail("Zandronum's DECORATE parser has no # or @ clause; choose UZDoom for these")
    pattern, form = _FORMS[kind]
    match = pattern.match(rest)
    if match is None:
        fail(f"after {start}:{end}= {_KIND_NAMES[kind]} is written {form}")
    groups = match.groups()
    for index in (start, end):
        if not 0 <= index <= 255:
            fail(f"palette index {index} is out of range 0 to 255")
        if index >= palette_size:
            fail(f"index {index} is past this palette's last entry, {palette_size - 1}")
    if kind == "index":
        values = tuple(integer(g) for g in groups)
        last = min(palette_size, LUT_SIZE) - 1
        for index in values:
            if not 0 <= index <= last:
                fail(f"target index {index} is outside this palette's 0 to {last}")
    elif kind == "desaturate":
        values = tuple(float(g) for g in groups)
    else:
        values = tuple(integer(g) for g in groups)
        components = values[1:] if kind == "tint" else values
        if any(not 0 <= c <= 255 for c in components):
            fail("each colour component is 0 to 255")
        if kind == "tint" and not 0 <= values[0] <= 100:
            fail(f"a tint amount is a percentage, 0 to 100, not {values[0]}")
    return Clause(kind, start, end, values, text)


_KIND_NAMES = {
    "index": "an index range",
    "colour": "a colour range",
    "desaturate": "a desaturated range",
    "colourise": "a colourisation",
    "tint": "a tint",
}


def build_table(clauses, palette: Palette, engine: str = "zandronum") -> np.ndarray:
    """The read-only `uint8[256]` the clauses make, starting from the
    identity, each later clause overriding earlier ones per index."""
    if engine not in dict(ENGINES):
        raise ValueError(f"engine is one of {[key for key, _ in ENGINES]}, not {engine!r}")
    table = np.arange(LUT_SIZE, dtype=np.int64)
    base = palette.entries[:, :3].astype(np.int64)
    for clause in clauses:
        if clause.kind == "index":
            pairs = _index_range(clause, engine)
            for i, k in pairs:
                table[i] = k
            continue
        indices, colours = _colours(clause, base, engine)
        if indices:
            table[indices] = _pick(palette, colours)
    result = np.ascontiguousarray(table, dtype=np.uint8)
    result.flags.writeable = False
    return result


def translation_table(text: str, palette: Palette, engine: str = "zandronum") -> np.ndarray:
    """`parse` then `build_table` against `palette`."""
    return build_table(parse(text, engine, len(palette)), palette, engine)


def _c_div(a: int, b: int) -> int:
    """C integer division: truncates toward zero, where `//` floors."""
    q = abs(a) // abs(b)
    return q if (a >= 0) == (b > 0) else -q


def _c_round(x: float) -> int:
    """C `round`: halves away from zero, where Python's rounds to even."""
    return math.floor(x + 0.5) if x >= 0 else -math.floor(-x + 0.5)


def _byte(value: int) -> int:
    """A C conversion to `uint8_t`, which wraps."""
    return int(value) & 0xFF


# `_index_range` and `_colours` below transcribe two engines' translation
# arithmetic. The Zandronum branches and the desaturation clause follow
# `FRemapTable::AddIndexRange`, `AddColorRange` and `AddDesaturation` in
# Zandronum's `src/r_data/r_translate.cpp`, which carries this notice:
#
# Copyright 1998-2006 Randy Heit
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions
# are met:
#
# 1. Redistributions of source code must retain the above copyright
#    notice, this list of conditions and the following disclaimer.
# 2. Redistributions in binary form must reproduce the above copyright
#    notice, this list of conditions and the following disclaimer in the
#    documentation and/or other materials provided with the distribution.
# 3. The name of the author may not be used to endorse or promote products
#    derived from this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE AUTHOR ``AS IS'' AND ANY EXPRESS OR
# IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES
# OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED.
# IN NO EVENT SHALL THE AUTHOR BE LIABLE FOR ANY DIRECT, INDIRECT,
# INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT
# NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
# DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
# THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
# (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF
# THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#
# The UZDoom branches, the colourisation and the tint follow the same
# functions and `AddColourisation` and `AddTint` in UZDoom's
# `src/common/engine/palettecontainer.cpp`, GPL-3.0-or-later (code written
# prior to 2026 also BSD-3-Clause), whose header carries:
#
# Copyright 1998-2016 Marisa Heit
# Copyright 2007-2016 Christoph Oelckers
# Copyright 2020-2025 GZDoom Maintainers and Contributors
# Copyright 2025-2026 UZDoom Maintainers and Contributors
def _index_range(clause: Clause, engine: str) -> list[tuple[int, int]]:
    start, end = clause.start, clause.end
    pal1, pal2 = clause.values
    if start > end:
        start, end, pal1, pal2 = end, start, pal2, pal1
    elif start == end:
        return [(start, pal1)]
    pairs = []
    if engine == "uzdoom":
        palcol = float(pal1)
        palstep = (pal2 - palcol) / (end - start)
        for i in range(start, end + 1):
            pairs.append((i, _c_round(palcol)))
            palcol += palstep
    else:
        palcol = pal1 << _FRACBITS
        palstep = _c_div((pal2 << _FRACBITS) - palcol, end - start)
        for i in range(start, end + 1):
            pairs.append((i, palcol >> _FRACBITS))
            palcol += palstep
    return pairs


def _colours(clause: Clause, base: np.ndarray, engine: str) -> tuple[list, list]:
    """The indices a colour clause writes and the RGB each is matched from."""
    kind, start, end, v = clause.kind, clause.start, clause.end, clause.values
    indices, colours = [], []
    if kind == "colour":
        first, last = v[:3], v[3:]
        if start > end:
            start, end = end, start
            first, last = last, first
        if engine == "uzdoom":
            current = [float(c) for c in first]
            steps = [float(b) - float(a) for a, b in zip(first, last)]
            if start != end:
                steps = [s / (end - start) for s in steps]
            for i in range(start, end + 1):
                indices.append(i)
                colours.append(tuple(_byte(int(c)) for c in current))
                current = [c + s for c, s in zip(current, steps)]
        else:
            current = [c << _FRACBITS for c in first]
            steps = [(b << _FRACBITS) - (a << _FRACBITS) for a, b in zip(first, last)]
            if start != end:
                steps = [_c_div(s, end - start) for s in steps]
            for i in range(start, end + 1):
                indices.append(i)
                colours.append(tuple(_byte(c >> _FRACBITS) for c in current))
                current = [c + s for c, s in zip(current, steps)]
        return indices, colours
    if kind == "desaturate":
        f = [min(2.0, max(0.0, x)) for x in v]
        low, high = f[:3], f[3:]
        if start > end:
            start, end = end, start
            low, high = high, low
        span = [h - lo for lo, h in zip(low, high)]
        offset = [lo * 255 for lo in low]
        for c in range(start, end + 1):
            r, g, b = (int(x) for x in base[c])
            intensity = (r * 77 + g * 143 + b * 37) / 256.0
            indices.append(c)
            colours.append(tuple(
                _byte(min(255, int(o + intensity * s))) for o, s in zip(offset, span)
            ))
        return indices, colours
    if kind == "colourise":
        for i in range(start, end):
            br, bg, bb = (float(x) for x in base[i])
            grey = (br * 0.299 + bg * 0.587 + bb * 0.114) / 255.0
            grey = min(grey, 1.0)
            indices.append(i)
            colours.append(tuple(_byte(int(c * grey)) for c in v))
        return indices, colours
    # tint: single precision throughout, as the engine declares it.
    f32 = np.float32
    amount, *rgb = v
    a = f32(amount) * f32(0.01)
    ia = f32(1.0) - a
    for i in range(start, end):
        indices.append(i)
        colours.append(tuple(
            _byte(int(f32(base_c) * ia + f32(tint_c) * a)) for base_c, tint_c in zip(base[i], rgb)
        ))
    return indices, colours


def _pick(palette: Palette, colours) -> np.ndarray:
    """The engines' colour matcher over this palette: indices 1 to 254, the
    first minimum winning, transparency ignored."""
    try:
        return palette.nearest_indices(
            np.asarray(colours, dtype=np.int64), exclude=_NEVER_PICKED, exclude_transparent=False,
        ).astype(np.int64)
    except ValueError:
        raise TranslationError(
            0, "", "a colour clause needs a palette entry from 1 to 254 to match to",
        ) from None
