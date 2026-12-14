"""Paint.NET Gradient Mapping presets: reading a `.xml` preset file into
Gradient Map option values. One-way: nothing here writes the format.

The file is pyrochild's Gradient Mapping plugin's: a `Gradient` root whose
`Colors` hold `ColorBgra` elements (B, G, R and A attributes, in that
order) and whose optional `Positions` hold one `double` per colour, 0 to 1.
Newer files also carry `InputChannel`, `Offset`, `Wrap` and `LockAlpha` on
the root.

**Parsed through `guarded_xml`, refusing any DTD**, and the read is bounded
at the read itself: a real preset is under a kilobyte.

**Stop positions move up half a step.** The plugin's luminosity rounds
down where daubED's rounds to nearest, so it reads each colour about half
a level darker. Moving every stop up by 0.5 on the 0..255 axis samples the
plugin's gradient half a level lower, the closest one ramp can come; steep
presets still differ visibly, since a level daubED gives one colour is
split between two in Paint.NET. The import always blends in linear light,
as the plugin does.

**A file without any of the four settings is a partial preset**: its values
hold the gradient alone, so applying it leaves Map by, Offset, Wrap and
Alpha as they were. The plugin would reset them, Preserve Alpha off
included, which turns a sprite's transparent background opaque. A file
naming any of the four gets all four, absent ones at the plugin's defaults.

Stdlib only and Qt-free, like the rest of `io/`.
"""

from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np

from daubed.core.gradient_map import (
    ALPHA_FROM_GRADIENT,
    INTERP_LINEAR,
    MAX_STOPS,
    PDN_CHANNELS,
    canonical_stops,
    linear_to_srgb,
    srgb_to_linear,
    stops_preset,
)
from daubed.io import guarded_xml

#: The most a preset file may hold. The plugin's own files are under 1 KB.
MAX_BYTES = 65536

#: The plugin's defaults for the four settings a file may leave out.
PDN_DEFAULTS = {"InputChannel": "L", "Offset": "0", "Wrap": "true", "LockAlpha": "false"}

_SETTINGS = tuple(PDN_DEFAULTS)
_BOOLEANS = {"true": True, "1": True, "false": False, "0": False}
_INTEGER = re.compile(r"\s*[+-]?[0-9]+\s*\Z")


class PdnGradientError(ValueError):
    """A file is not a Paint.NET gradient preset this build can read. The
    message is user-worded."""


class _Reader:
    """Collects the root's attributes, each colour's attributes and each
    position's text, and nothing else."""

    def __init__(self) -> None:
        self.root: dict | None = None
        self.colours: list[dict] = []
        self.positions: list[str] = []
        self.has_colours = False
        self.has_positions = False
        self._stack: list[str] = []
        self._text: list[str] | None = None

    def start(self, name, attributes) -> None:
        parent = self._stack[-1] if self._stack else None
        self._stack.append(name)
        if parent is None:
            if name != "Gradient":
                raise guarded_xml.XmlRefused(f"the root element is {name!r}, not 'Gradient'")
            self.root = dict(attributes)
        elif parent == "Gradient" and name == "Colors":
            self.has_colours = True
        elif parent == "Gradient" and name == "Positions":
            self.has_positions = True
        elif parent == "Colors" and name == "ColorBgra":
            self.colours.append(dict(attributes))
        elif parent == "Positions" and name == "double":
            self._text = []

    def end(self, name) -> None:
        self._stack.pop()
        if name == "double" and self._text is not None:
            self.positions.append("".join(self._text))
            self._text = None

    def characters(self, data) -> None:
        if self._text is not None:
            self._text.append(data)


def _parse(data: bytes) -> _Reader:
    reader = _Reader()
    try:
        guarded_xml.parse(data, reader.start, reader.end, reader.characters)
    except guarded_xml.XmlRefused as exc:
        raise PdnGradientError(str(exc)) from exc
    return reader


def _channel(attributes: dict, letter: str) -> int:
    raw = attributes.get(letter)
    if raw is None:
        raise PdnGradientError(f"a colour has no {letter} value")
    if not _INTEGER.match(raw) or not 0 <= int(raw) <= 255:
        raise PdnGradientError(f"a colour's {letter} is {raw!r}, not a whole number 0..255")
    return int(raw)


def _position(text: str) -> float:
    """A position on daubED's 0..255 axis, moved up half a step. May land
    past 255; `_shifted_stops` brings it back."""
    try:
        if "_" in text:
            raise ValueError
        value = float(text)
    except ValueError:
        raise PdnGradientError(f"a position is {text.strip()!r}, not a number") from None
    if not math.isfinite(value):
        raise PdnGradientError(f"a position is {text.strip()!r}, not a finite number")
    return min(max(value, 0.0), 1.0) * 255.0 + 0.5


def _linear_blend(left, right, t: float) -> tuple:
    """The colour `t` of the way from `left` to `right`, blended as Linear
    light blends (alpha-weighted, in linear light), rounded to levels."""
    weights = np.array([(1.0 - t) * left[3], t * right[3]])
    total = weights.sum()
    weights = weights / total if total > 0 else np.array([1.0 - t, t])
    linear = srgb_to_linear(np.array([left[:3], right[:3]], dtype=np.float64))
    rgb = linear_to_srgb(weights @ linear)
    alpha = left[3] * (1.0 - t) + right[3] * t
    return tuple(int(v) for v in np.rint(np.clip([*rgb, alpha], 0.0, 255.0)))


def _shifted_stops(pairs: list) -> tuple:
    """`pairs`, sorted stably as the plugin's `SetPositions` sorts them,
    with every stop the shift pushed past 255 replaced by one stop at 255.

    That stop takes the colour the gradient has at 255, so the last segment
    keeps its slope; holding a stop's own colour there would squeeze the
    segment into half a step less and miss the plugin by several levels at
    the top end of a steep preset.
    """
    ordered = sorted(pairs, key=lambda pair: pair[0])
    kept = [pair for pair in ordered if pair[0] <= 255.0]
    beyond = [pair for pair in ordered if pair[0] > 255.0]
    if not kept:
        colour = beyond[0][1]
        return canonical_stops(((0, colour), (255, colour)))
    if beyond:
        (left_pos, left), (right_pos, right) = kept[-1], beyond[0]
        t = (255.0 - left_pos) / (right_pos - left_pos)
        kept.append((255, _linear_blend(left, right, t)))
    if len(kept) == 1:
        kept.append((255, kept[0][1]))
    return canonical_stops(kept)


def _stops(reader: _Reader) -> tuple:
    if not reader.has_colours:
        raise PdnGradientError("the file has no Colors")
    count = len(reader.colours)
    if count == 0:
        raise PdnGradientError("the file's Colors holds no colours")
    if count > MAX_STOPS:
        raise PdnGradientError(
            f"the file holds {count} colours, and a gradient here holds at most {MAX_STOPS}"
        )
    colours = [
        tuple(_channel(attributes, letter) for letter in "RGBA") for attributes in reader.colours
    ]
    if reader.has_positions:
        if len(reader.positions) != count:
            raise PdnGradientError(
                f"the file holds {count} colours but {len(reader.positions)} positions"
            )
        positions = [_position(text) for text in reader.positions]
    elif count == 1:
        positions = [0.0]
    else:
        positions = [k * 255.0 / (count - 1) + 0.5 for k in range(count)]
    if count == 1:
        return canonical_stops(((0, colours[0]), (255, colours[0])))
    return _shifted_stops(list(zip(positions, colours)))


def _boolean(name: str, raw: str) -> bool:
    value = _BOOLEANS.get(raw.strip().lower())
    if value is None:
        raise PdnGradientError(f"{name} is {raw!r}, not true or false")
    return value


def _settings(root: dict) -> dict:
    """The four settings as Gradient Map values, or {} when the file names
    none of them."""
    if not any(name in root for name in _SETTINGS):
        return {}
    raw = {name: root.get(name, default) for name, default in PDN_DEFAULTS.items()}
    letter = raw["InputChannel"].strip().upper()
    if letter not in PDN_CHANNELS:
        offered = ", ".join(PDN_CHANNELS)
        raise PdnGradientError(
            f"InputChannel is {raw['InputChannel']!r}, not one of {offered}"
        )
    if not _INTEGER.match(raw["Offset"]):
        raise PdnGradientError(f"Offset is {raw['Offset']!r}, not a whole number")
    offset = int(raw["Offset"])
    wrap = _boolean("Wrap", raw["Wrap"])
    # Wrapped, any offset is one modulo 256 (sign kept); held, past 255 is all the way.
    if wrap:
        offset = abs(offset) % 256 * (1 if offset >= 0 else -1)
    else:
        offset = max(-255, min(255, offset))
    lock_alpha = _boolean("LockAlpha", raw["LockAlpha"])
    return {
        "channel": PDN_CHANNELS[letter],
        "offset": offset,
        "wrap": wrap,
        "alpha": "keep" if lock_alpha else ALPHA_FROM_GRADIENT,
    }


def read_pdn_gradient_bytes(data: bytes) -> dict:
    """Gradient Map values for the preset `data` holds, or
    `PdnGradientError` saying why it is not one."""
    if len(data) > MAX_BYTES:
        raise PdnGradientError(f"the file is over {MAX_BYTES // 1024} KB, too large for a preset")
    reader = _parse(data)
    values = stops_preset(_stops(reader), INTERP_LINEAR)
    values.update(_settings(reader.root or {}))
    return values


def read_pdn_gradient(path) -> dict:
    """Gradient Map values for the preset at `path`. Raises
    `PdnGradientError` for a file that is not one, and `OSError` for one
    that cannot be read."""
    with Path(path).open("rb") as handle:
        data = handle.read(MAX_BYTES + 1)
    return read_pdn_gradient_bytes(data)


__all__ = [
    "MAX_BYTES",
    "PDN_DEFAULTS",
    "PdnGradientError",
    "read_pdn_gradient",
    "read_pdn_gradient_bytes",
]
