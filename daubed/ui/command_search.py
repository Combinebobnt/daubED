"""Find Command's matching rule: which commands a typed query finds, in order.

**Qt-free, like `command_registry`.** The window builds the `Entry` rows (it
alone knows a command's menu path and whether it can run now) and this module
only scores them, so the ranking is testable over a hand-written table with no
window at all.

**Every query word must hit somewhere or the command is out.** Per word, the
best of: the start of a label word, the start of a keyword, anywhere in the
label, a whole key ("ctrl+m"), a fuzzy subsequence of the label, the start of
a menu path word, the start of a status tip word. The weights are a starting
point, tuned by feel; the tests pin orderings, never numbers.

**The run rule keeps fuzzy matching honest.** A fuzzy match splits into runs
of adjacent matched characters, and each run must either begin a word or be at
least three characters long. Without it "glow" finds Merge Layer Down through
four scattered letters, and every short query lists half the program.

**British and American spellings are folded together** (colour/color,
grey/gray, centre/center), since the menus mix them ("Color Balance",
"Recolour") and a user types whichever they were taught.
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import NamedTuple

#: Search words a command's own wording hides, by command id. A test requires
#: every key to be a command this build has, so a rename cannot orphan a row.
KEYWORDS: dict[str, tuple[str, ...]] = {
    "image-make-brightmap": ("glow", "fullbright", "emissive", "bright map"),
    "image-flatten": ("merge all",),
    "image-resize": ("scale", "resample"),
    "image-canvas-size": ("pad", "enlarge", "border"),
    "image-trim": ("trim",),
    "image-crop": ("trim",),
    "image-offset": ("wrap", "scroll", "shift"),
    "image-offsets": ("grab", "grab offsets", "origin", "hotspot"),
    "adjustments-posterize": ("reduce colours", "levels count"),
    "palette-to-indexed": ("quantise", "quantize", "palette"),
    "palette-to-rgba": ("truecolour", "rgb"),
    "adjustments-invert": ("negative",),
    "adjustments-hue_saturation": ("hue", "saturation", "lightness"),
    "edit-select-all": ("all",),
    "edit-deselect": ("select none", "clear selection"),
    "help-shortcuts": ("keys", "keybinds", "hotkeys"),
    "help-contents": ("manual", "documentation"),
    "edit-preferences": ("settings", "options", "config"),
}

_SPELLINGS = (("colour", "color"), ("grey", "gray"), ("centre", "center"))
_SEPARATORS = re.compile(r"[-/>_]")
_SPACES = re.compile(r"\s+")


class Entry(NamedTuple):
    """One row the palette can show. `keys` are display strings ("Ctrl+M");
    `checked` is None for an action that cannot be ticked."""

    id: str
    label: str
    path: str
    keys: tuple[str, ...]
    tip: str
    keywords: tuple[str, ...]
    enabled: bool
    reason: str
    checked: bool | None


def _fold(text: str, *, to_british: bool = False) -> str:
    for british, american in _SPELLINGS:
        text = text.replace(american, british) if to_british else text.replace(british, american)
    return text


def _plain(text: str) -> str:
    """Lowercased, `&` dropped, separators spaced; same length minus `&`."""
    text = text.replace("&", "").lower()
    return _SEPARATORS.sub(" ", text)


def normalise(text: str, *, to_british: bool = False) -> str:
    """The form both sides of a comparison are reduced to: American
    spellings by default, British with `to_british`."""
    text = _plain(text).strip()
    for ellipsis in ("...", "…"):
        text = text.removesuffix(ellipsis)
    return _SPACES.sub(" ", _fold(text, to_british=to_british)).strip()


def _key_text(key: str) -> str:
    """A key string for comparison: separators other than `+` survive."""
    return key.replace(" ", "").lower()


def _words(text: str) -> list[str]:
    return text.split()


def _prefix_of_word(token: str, text: str) -> int:
    """-1 for no hit, else the index of the first word `token` starts."""
    for index, word in enumerate(_words(text)):
        if word.startswith(token):
            return index
    return -1


@lru_cache(maxsize=4096)
def fuzzy_runs(token: str, text: str) -> tuple[tuple[int, int], ...] | None:
    """The best set of runs placing `token` in `text` under the run rule.

    Each run is `(start, end)` in `text`. Best means the most runs beginning a
    word, then the fewest runs. None when no placement obeys the rule.
    """
    if not token:
        return ()

    def word_start(position: int) -> bool:
        return position == 0 or text[position - 1] == " "

    @lru_cache(maxsize=None)
    def place(i: int, j: int):
        # Best (score, runs) for token[i:] within text[j:], or None.
        if i == len(token):
            return (0, ())
        best = None
        for start in range(j, len(text)):
            if text[start] != token[i]:
                continue
            length = 0
            while (
                i + length < len(token)
                and start + length < len(text)
                and text[start + length] == token[i + length]
            ):
                length += 1
            for size in range(length, 0, -1):
                at_word = word_start(start)
                if not at_word and size < 3:
                    continue
                rest = place(i + size, start + size)
                if rest is None:
                    continue
                score = rest[0] + (5 if at_word else 0) - 2
                if best is None or score > best[0]:
                    best = (score, ((start, start + size),) + rest[1])
        return best

    found = place(0, 0)
    return None if found is None else found[1]


def _fuzzy_score(token: str, label: str) -> int | None:
    runs = fuzzy_runs(token, label)
    if runs is None:
        return None
    starts = sum(1 for start, _ in runs if start == 0 or label[start - 1] == " ")
    return 30 + 5 * starts - 2 * len(runs)


def _token_score(token: str, fields) -> int | None:
    label, path, tip, keywords = fields
    scores = []
    word = _prefix_of_word(token, label)
    if word >= 0:
        scores.append(120 if word == 0 else 100)
    if any(_prefix_of_word(token, keyword) >= 0 for keyword in keywords):
        scores.append(80)
    if token in label:
        scores.append(60)
    if not scores:
        fuzzy = _fuzzy_score(token, label)
        if fuzzy is not None:
            scores.append(fuzzy)
    if _prefix_of_word(token, path) >= 0:
        scores.append(20)
    if len(token) >= 3 and _prefix_of_word(token, tip) >= 0:
        scores.append(10)
    return max(scores) if scores else None


def tokens(query: str) -> list[str]:
    """A query's words, normalised; a key-like word keeps its `+`."""
    return normalise(query).split()


def _fields(entry: Entry, to_british: bool):
    return (
        normalise(entry.label, to_british=to_british),
        normalise(entry.path, to_british=to_british),
        normalise(entry.tip, to_british=to_british),
        tuple(normalise(keyword, to_british=to_british) for keyword in entry.keywords),
    )


def _word_score(word: str, entry: Entry, spellings) -> int | None:
    """One typed word's score. A word that is a whole key ("ctrl+-") is
    compared raw, before separators become spaces; otherwise each piece it
    normalises into must hit, under either spelling."""
    key_hit = 50 if any(word == _key_text(key) for key in entry.keys) else None
    total = 0
    for to_british, fields in spellings:
        pieces = normalise(word, to_british=to_british).split()
        hits = [_token_score(piece, fields) for piece in pieces]
        if pieces and None not in hits:
            total = max(total, sum(hits))
    if total:
        return max(total, key_hit or 0)
    return key_hit


def score(query: str, entry: Entry) -> int | None:
    """The entry's score for `query`, or None when any word misses."""
    spellings = ((False, _fields(entry, False)), (True, _fields(entry, True)))
    total = 0
    for word in query.lower().split():
        hit = _word_score(word, entry, spellings)
        if hit is None:
            return None
        total += hit
    return total


def rank(query: str, entries, recent=()) -> list[Entry]:
    """The entries `query` finds, best first.

    Ties go to the more recently run command, then to one that can run now,
    then to registry order. An empty query lists the recents first, most
    recent first, then everything else in registry order.
    """
    recency = {command_id: index for index, command_id in enumerate(recent)}
    unranked = len(recency)
    if not tokens(query):
        ordered = sorted(
            enumerate(entries),
            key=lambda pair: (recency.get(pair[1].id, unranked), pair[0]),
        )
        return [entry for _, entry in ordered]
    scored = []
    for order, entry in enumerate(entries):
        value = score(query, entry)
        if value is not None:
            scored.append(
                (-value, recency.get(entry.id, unranked), not entry.enabled, order, entry)
            )
    scored.sort(key=lambda row: row[:4])
    return [row[4] for row in scored]


def matched_keyword(query: str, entry: Entry) -> str:
    """The first keyword a query word starts, when the label itself does not
    hold that word: what the row's second line names to explain the hit."""
    label = normalise(entry.label)
    for token in tokens(query):
        if token in label or fuzzy_runs(token, label) is not None:
            continue
        for keyword in entry.keywords:
            if _prefix_of_word(token, normalise(keyword)) >= 0:
                return keyword
    return ""


def _same_length(text: str) -> str:
    """Lowercased with separators spaced, every character kept, so an index
    into the result is an index into `text`."""
    return _SEPARATORS.sub(" ", text.lower())


def match_spans(query: str, label: str) -> list[tuple[int, int]]:
    """Character ranges of `label` to draw bold, merged and sorted.

    Compared on the label's lowercased text, so indices are the label's own;
    a hit only the spelling fold explains is not drawn.
    """
    text = _same_length(label)
    spans = []
    for token in _same_length(query).split():
        start = -1
        for match in re.finditer(r"\S+", text):
            if match.group().startswith(token):
                start = match.start()
                break
        if start < 0:
            start = text.find(token)
        if start >= 0:
            spans.append((start, start + len(token)))
            continue
        runs = fuzzy_runs(token, text)
        if runs:
            spans.extend(runs)
    merged: list[tuple[int, int]] = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged
