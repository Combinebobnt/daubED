"""The favourites strip: a small, app-level set of colours a user collects.

**Not a palette, and deliberately not document state.** A document palette is
256 authoritative entries edited through the history commands; this is a
collection of RGBA colours kept as an application preference, the same on
every document. Nothing here is undoable, for the same reason `document_set.py`
gives: there is no history tier above the document for it to belong to.

**Empty construction stays empty; first use is `starter()`.** Clear means an
empty collection, so the starter colours are a separate factory the window
calls once, when no collection has ever been stored.

**Frozen, like `Palette`.** Every edit returns a new value and the owner
reassigns, so a holder of the old value can never see it change underneath it.

**Position only, never index space.** A favourite is an RGBA 4-tuple; whether
an indexed document can use it is a question the UI asks that document's
palette, exact match only, not something stored here.

**The hex form is this module's own**, `#rrggbbaa` lowercase, because the
settings layer has no business knowing a colour grammar. That is also why
per-entry validation lives in `from_json_ready` rather than in the settings
property: the property can reject a blob that is not a list, but only this
module can say whether a string is a colour.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from daubed.core.availability import Availability

#: How many colours the strip holds. Capacity and layout are independent once
#: the strip wraps to its width and scrolls. 256 so a whole palette file, whose
#: every reader caps a block at 256 entries, loads in one go.
CAPACITY = 256

#: Picker accepts remembered for this session, most recent first.
RECENT_CAPACITY = 10

#: The colours a first run starts with, laid out for the default 16x2 strip.
#: Top row: a grey ramp from black to white and fully transparent, then eight
#: hues at full brightness (red, orange, yellow, green, cyan, blue, violet,
#: magenta). Bottom row: earth tones (skin, tan, dark skin, dark brown, two
#: greens, two blues), then the same eight hues at half brightness, rounded
#: down (FF to 7F, 7F to 3F), each under its bright counterpart.
STARTER_COLOURS: tuple[tuple[int, int, int, int], ...] = tuple(
    tuple(int(code[i:i + 2], 16) for i in (0, 2, 4, 6))
    for code in (
        "000000ff 2a2a2aff 555555ff 7f7f7fff aaaaaaff d4d4d4ff ffffffff 00000000 "
        "ff0000ff ff7f00ff ffff00ff 00ff00ff 00ffffff 0000ffff 7f00ffff ff00ffff "
        "f0c8a0ff c8a064ff 7a4528ff 46291aff 7f9f3fff 2f4f1fff 7fafdfff 3f4f6fff "
        "7f0000ff 7f3f00ff 7f7f00ff 007f00ff 007f7fff 00007fff 3f007fff 7f007fff"
    ).split()
)

FULL_REASON = f"The favourites strip is full ({CAPACITY} colours)."
PRESENT_REASON = "That colour is already a favourite."
SAME_COLOUR_REASON = "The selected favourite is already that colour."
NOTHING_TO_SAVE_REASON = "There are no favourites to save."

_HEX = re.compile(r"#[0-9a-fA-F]{8}")


def _normalised(rgba) -> tuple[int, int, int, int]:
    """`rgba` as a plain tuple of four ints in 0..255, or `ValueError`.

    Strict so that every colour the model accepts survives its own hex form:
    a channel of 256 would format as three digits and be discarded on reload.
    """
    try:
        channels = tuple(rgba)
    except TypeError:
        raise ValueError(f"not an RGBA colour: {rgba!r}") from None
    if len(channels) != 4:
        raise ValueError(f"not an RGBA colour: {rgba!r}")
    out = []
    for channel in channels:
        try:
            value = int(channel)
        except (TypeError, ValueError):
            raise ValueError(f"not an RGBA colour: {rgba!r}") from None
        if isinstance(channel, (bool, str)) or value != channel:
            raise ValueError(f"not an RGBA colour: {rgba!r}")
        if not 0 <= value <= 255:
            raise ValueError(f"channel out of range in {rgba!r}")
        out.append(value)
    return tuple(out)


def to_hex(rgba) -> str:
    """`#rrggbbaa`, lowercase. Alpha is always written, even when opaque."""
    r, g, b, a = _normalised(rgba)
    return f"#{r:02x}{g:02x}{b:02x}{a:02x}"


def from_hex(text) -> tuple[int, int, int, int] | None:
    """The inverse of `to_hex`, or None for anything that is not exactly
    `#` plus eight hex digits (case-insensitive)."""
    if not isinstance(text, str) or _HEX.fullmatch(text) is None:
        return None
    return tuple(int(text[i : i + 2], 16) for i in (1, 3, 5, 7))


@dataclass(frozen=True)
class FavouriteColours:
    """An ordered, duplicate-free sequence of at most `CAPACITY` RGBA colours.

    Duplicates are judged on all four channels: an opaque red and a
    half-transparent red are two favourites, because an indexed palette can
    hold both and they are different entries there.
    """

    colours: tuple[tuple[int, int, int, int], ...] = ()

    def __post_init__(self) -> None:
        clean = tuple(_normalised(c) for c in self.colours)
        if len(set(clean)) != len(clean):
            raise ValueError("favourite colours must not repeat")
        if len(clean) > CAPACITY:
            raise ValueError(f"more than {CAPACITY} favourite colours")
        # A frozen dataclass blocks plain assignment; this is construction.
        object.__setattr__(self, "colours", clean)

    @classmethod
    def starter(cls) -> FavouriteColours:
        """The first-run collection, `STARTER_COLOURS`."""
        return cls(STARTER_COLOURS)

    @classmethod
    def deduplicated(cls, colours) -> FavouriteColours:
        """`colours` with every later repeat dropped, first occurrence kept.
        More distinct colours than `CAPACITY` is a `ValueError`, never a
        silent truncation."""
        kept: dict[tuple[int, int, int, int], None] = {}
        for colour in colours:
            kept.setdefault(_normalised(colour), None)
        return cls(tuple(kept))

    def __len__(self) -> int:
        return len(self.colours)

    def __iter__(self):
        return iter(self.colours)

    def __getitem__(self, slot: int) -> tuple[int, int, int, int]:
        return self.colours[self._checked_slot(slot)]

    def __contains__(self, rgba) -> bool:
        try:
            return _normalised(rgba) in self.colours
        except ValueError:
            return False

    @property
    def is_full(self) -> bool:
        return len(self.colours) >= CAPACITY

    def add_availability(self, rgba) -> Availability:
        """Whether `add(rgba)` would put a new colour in, and if not, why.

        A duplicate reports as unavailable even though `add` accepts it as a
        no-op: an Add button that does nothing visible should say so.
        """
        if rgba in self:
            return Availability(False, PRESENT_REASON)
        if self.is_full:
            return Availability(False, FULL_REASON)
        return Availability(True)

    def add(self, rgba) -> FavouriteColours:
        """This strip with `rgba` appended.

        A colour already present returns `self` unchanged rather than taking a
        second slot. A full strip raises `ValueError` carrying `FULL_REASON`:
        it refuses rather than silently evicting a colour the user chose.
        """
        colour = _normalised(rgba)
        if colour in self.colours:
            return self
        if self.is_full:
            raise ValueError(FULL_REASON)
        return FavouriteColours(self.colours + (colour,))

    def insert(self, slot: int, rgba) -> FavouriteColours:
        """This strip with `rgba` put in at `slot`, 0 up to and including the
        length (the length appends, which is what `add` means). A colour
        already present returns `self`, as `add` does; a full strip raises
        `ValueError` carrying `FULL_REASON`."""
        colour = _normalised(rgba)
        if isinstance(slot, bool) or not 0 <= int(slot) <= len(self.colours):
            raise IndexError(f"no favourite position {slot!r}")
        if colour in self.colours:
            return self
        if self.is_full:
            raise ValueError(FULL_REASON)
        slot = int(slot)
        return FavouriteColours(self.colours[:slot] + (colour,) + self.colours[slot:])

    def replace_availability(self, slot: int, rgba) -> Availability:
        """Whether `replace(slot, rgba)` would change a colour, and if not,
        why: that slot already holds it, or another slot does, which would
        make the strip repeat a colour."""
        colour = _normalised(rgba)
        if self[slot] == colour:
            return Availability(False, SAME_COLOUR_REASON)
        if colour in self.colours:
            return Availability(False, PRESENT_REASON)
        return Availability(True)

    def replace(self, slot: int, rgba) -> FavouriteColours:
        """This strip with the colour at `slot` changed to `rgba`. The same
        colour returns `self`; a colour held by another slot raises
        `ValueError` carrying `PRESENT_REASON`."""
        slot = self._checked_slot(slot)
        colour = _normalised(rgba)
        if self.colours[slot] == colour:
            return self
        if colour in self.colours:
            raise ValueError(PRESENT_REASON)
        return FavouriteColours(
            self.colours[:slot] + (colour,) + self.colours[slot + 1 :]
        )

    def move(self, source: int, target: int) -> FavouriteColours:
        """This strip with the colour at `source` moved to `target`.

        **`target` counts in the list after the colour has been taken out**,
        so it runs from 0 to the length minus one, and moving to the end is
        `len(self) - 1`. `source == target` returns `self`.
        """
        source = self._checked_slot(source)
        target = self._checked_slot(target)
        if source == target:
            return self
        colour = self.colours[source]
        rest = self.colours[:source] + self.colours[source + 1 :]
        return FavouriteColours(rest[:target] + (colour,) + rest[target:])

    def remove(self, slot: int) -> FavouriteColours:
        """This strip without the colour at `slot`. Negative slots are an
        `IndexError`, not Python's count-from-the-end."""
        slot = self._checked_slot(slot)
        return FavouriteColours(self.colours[:slot] + self.colours[slot + 1 :])

    def clear(self) -> FavouriteColours:
        return FavouriteColours()

    def _checked_slot(self, slot: int) -> int:
        if isinstance(slot, bool) or not 0 <= int(slot) < len(self.colours):
            raise IndexError(f"no favourite in slot {slot!r}")
        return int(slot)

    def to_json_ready(self) -> list[str]:
        """One `#rrggbbaa` string per colour, in slot order."""
        return [to_hex(c) for c in self.colours]

    @classmethod
    def from_json_ready(cls, data) -> FavouriteColours:
        """The inverse of `to_json_ready`, **discarding rather than repairing**.

        An entry that is not `#` plus eight hex digits is dropped and the rest
        kept; a later repeat of a colour is dropped; entries past `CAPACITY`
        are dropped. Anything that is not a list at all yields an empty strip.
        """
        if not isinstance(data, list):
            return cls()
        kept: list[tuple[int, int, int, int]] = []
        for entry in data:
            colour = from_hex(entry)
            if colour is None or colour in kept:
                continue
            kept.append(colour)
            if len(kept) == CAPACITY:
                break
        return cls(tuple(kept))


@dataclass(frozen=True)
class RecentColours:
    """Session-only picker history, unique on exact RGBA, newest first."""

    colours: tuple[tuple[int, int, int, int], ...] = ()

    def __post_init__(self) -> None:
        clean = tuple(_normalised(c) for c in self.colours)
        if len(set(clean)) != len(clean):
            raise ValueError("recent colours must not repeat")
        if len(clean) > RECENT_CAPACITY:
            raise ValueError(f"more than {RECENT_CAPACITY} recent colours")
        object.__setattr__(self, "colours", clean)

    def pushed(self, rgba) -> RecentColours:
        """Move `rgba` to the front, dropping the oldest colour when full."""
        colour = _normalised(rgba)
        rest = tuple(c for c in self.colours if c != colour)
        return RecentColours(((colour,) + rest)[:RECENT_CAPACITY])


__all__ = [
    "CAPACITY",
    "FULL_REASON",
    "NOTHING_TO_SAVE_REASON",
    "PRESENT_REASON",
    "RECENT_CAPACITY",
    "SAME_COLOUR_REASON",
    "STARTER_COLOURS",
    "FavouriteColours",
    "RecentColours",
    "from_hex",
    "to_hex",
]
