"""SVG gradients: reading each `linearGradient` and `radialGradient` in an
`.svg` file into Gradient Map option values, which covers Krita's stop
gradients and Inkscape's. One-way: nothing here writes the format.

A gradient with no stops of its own takes them through `href` or `xlink:href`,
as Inkscape's do: a referencing gradient and the one it names are one ramp, so
two gradients that resolve alike give one preset. An `href` is followed
`MAX_REFERENCES` deep; a loop, a dangling or another file's reference, or a
`stop-color` this program has no value for (`currentColor`, `inherit`) refuses
that gradient alone, and the rest of the file still imports.

**Offsets are made monotonic, each at least the one before**, which is SVG's
own rule, and two stops at one offset are a hard step. An SVG blends colour and
opacity separately, where a stop's alpha here weights its neighbours, so a
segment that blends two alphas is fitted within a level (`fit_segment`) rather
than taken from its two ends. `color-interpolation: linearRGB` on the gradient
imports as Linear light, anything else as sRGB. Coordinates, `spreadMethod` and
`gradientTransform` place a gradient on a shape and have no meaning on a ramp.

Parsed through `guarded_xml`, which allows a DOCTYPE naming only an external
DTD, since real SVG files carry one, and refuses an internal subset. Element
and attribute names are compared without their prefix, so `svg:stop` is a stop
and `xlink:href` an `href`, and a file need not declare the prefix.

Numpy and stdlib only and Qt-free, like the rest of `io/`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from daubed.core.gradient_map import (
    INTERP_LINEAR,
    INTERP_SRGB,
    MAX_STOPS,
    canonical_stops,
    fit_segment,
    joined_stops,
    linear_to_srgb,
    srgb_to_linear,
    stops_preset,
)
from daubed.io import guarded_xml

#: The most a file may hold. A gradient library is far smaller; a drawing that
#: happens to hold gradients can be larger, but this is a preset import.
MAX_BYTES = 1 << 20

MAX_REFERENCES = 8

#: Gradients read from one file. Each is fitted on the UI thread, at up to 9 ms,
#: and 1 MiB holds about 9,000 of them.
MAX_GRADIENTS = 256

_GRADIENTS = ("linearGradient", "radialGradient")
_NUMBER = re.compile(r"[+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?\Z")
_HEX = re.compile(r"#(?:[0-9a-f]{3}|[0-9a-f]{6})\Z")
_FUNCTION = re.compile(r"rgba?\(([^()]*)\)\Z")

#: The CSS named colours.
NAMED_COLOURS = {
    "aliceblue": 0xf0f8ff, "antiquewhite": 0xfaebd7, "aqua": 0x00ffff, "aquamarine": 0x7fffd4,
    "azure": 0xf0ffff, "beige": 0xf5f5dc, "bisque": 0xffe4c4, "black": 0x000000,
    "blanchedalmond": 0xffebcd, "blue": 0x0000ff, "blueviolet": 0x8a2be2, "brown": 0xa52a2a,
    "burlywood": 0xdeb887, "cadetblue": 0x5f9ea0, "chartreuse": 0x7fff00,
    "chocolate": 0xd2691e, "coral": 0xff7f50, "cornflowerblue": 0x6495ed,
    "cornsilk": 0xfff8dc, "crimson": 0xdc143c, "cyan": 0x00ffff, "darkblue": 0x00008b,
    "darkcyan": 0x008b8b, "darkgoldenrod": 0xb8860b, "darkgray": 0xa9a9a9,
    "darkgreen": 0x006400, "darkgrey": 0xa9a9a9, "darkkhaki": 0xbdb76b,
    "darkmagenta": 0x8b008b, "darkolivegreen": 0x556b2f, "darkorange": 0xff8c00,
    "darkorchid": 0x9932cc, "darkred": 0x8b0000, "darksalmon": 0xe9967a,
    "darkseagreen": 0x8fbc8f, "darkslateblue": 0x483d8b, "darkslategray": 0x2f4f4f,
    "darkslategrey": 0x2f4f4f, "darkturquoise": 0x00ced1, "darkviolet": 0x9400d3,
    "deeppink": 0xff1493, "deepskyblue": 0x00bfff, "dimgray": 0x696969, "dimgrey": 0x696969,
    "dodgerblue": 0x1e90ff, "firebrick": 0xb22222, "floralwhite": 0xfffaf0,
    "forestgreen": 0x228b22, "fuchsia": 0xff00ff, "gainsboro": 0xdcdcdc,
    "ghostwhite": 0xf8f8ff, "gold": 0xffd700, "goldenrod": 0xdaa520, "gray": 0x808080,
    "green": 0x008000, "greenyellow": 0xadff2f, "grey": 0x808080, "honeydew": 0xf0fff0,
    "hotpink": 0xff69b4, "indianred": 0xcd5c5c, "indigo": 0x4b0082, "ivory": 0xfffff0,
    "khaki": 0xf0e68c, "lavender": 0xe6e6fa, "lavenderblush": 0xfff0f5, "lawngreen": 0x7cfc00,
    "lemonchiffon": 0xfffacd, "lightblue": 0xadd8e6, "lightcoral": 0xf08080,
    "lightcyan": 0xe0ffff, "lightgoldenrodyellow": 0xfafad2, "lightgray": 0xd3d3d3,
    "lightgreen": 0x90ee90, "lightgrey": 0xd3d3d3, "lightpink": 0xffb6c1,
    "lightsalmon": 0xffa07a, "lightseagreen": 0x20b2aa, "lightskyblue": 0x87cefa,
    "lightslategray": 0x778899, "lightslategrey": 0x778899, "lightsteelblue": 0xb0c4de,
    "lightyellow": 0xffffe0, "lime": 0x00ff00, "limegreen": 0x32cd32, "linen": 0xfaf0e6,
    "magenta": 0xff00ff, "maroon": 0x800000, "mediumaquamarine": 0x66cdaa,
    "mediumblue": 0x0000cd, "mediumorchid": 0xba55d3, "mediumpurple": 0x9370db,
    "mediumseagreen": 0x3cb371, "mediumslateblue": 0x7b68ee, "mediumspringgreen": 0x00fa9a,
    "mediumturquoise": 0x48d1cc, "mediumvioletred": 0xc71585, "midnightblue": 0x191970,
    "mintcream": 0xf5fffa, "mistyrose": 0xffe4e1, "moccasin": 0xffe4b5,
    "navajowhite": 0xffdead, "navy": 0x000080, "oldlace": 0xfdf5e6, "olive": 0x808000,
    "olivedrab": 0x6b8e23, "orange": 0xffa500, "orangered": 0xff4500, "orchid": 0xda70d6,
    "palegoldenrod": 0xeee8aa, "palegreen": 0x98fb98, "paleturquoise": 0xafeeee,
    "palevioletred": 0xdb7093, "papayawhip": 0xffefd5, "peachpuff": 0xffdab9,
    "peru": 0xcd853f, "pink": 0xffc0cb, "plum": 0xdda0dd, "powderblue": 0xb0e0e6,
    "purple": 0x800080, "rebeccapurple": 0x663399, "red": 0xff0000, "rosybrown": 0xbc8f8f,
    "royalblue": 0x4169e1, "saddlebrown": 0x8b4513, "salmon": 0xfa8072,
    "sandybrown": 0xf4a460, "seagreen": 0x2e8b57, "seashell": 0xfff5ee, "sienna": 0xa0522d,
    "silver": 0xc0c0c0, "skyblue": 0x87ceeb, "slateblue": 0x6a5acd, "slategray": 0x708090,
    "slategrey": 0x708090, "snow": 0xfffafa, "springgreen": 0x00ff7f, "steelblue": 0x4682b4,
    "tan": 0xd2b48c, "teal": 0x008080, "thistle": 0xd8bfd8, "tomato": 0xff6347,
    "turquoise": 0x40e0d0, "violet": 0xee82ee, "wheat": 0xf5deb3, "white": 0xffffff,
    "whitesmoke": 0xf5f5f5, "yellow": 0xffff00, "yellowgreen": 0x9acd32,
}


class SvgGradientError(ValueError):
    """A file, or one gradient in it, cannot be read. The message is
    user-worded."""


def _local(name: str) -> str:
    return name.rpartition(":")[2]


def _properties(attributes: dict) -> dict:
    """`attributes` with the `style` attribute's declarations on top, since
    a style beats a presentation attribute."""
    merged = {_local(name): value for name, value in attributes.items()}
    for declaration in merged.get("style", "").split(";"):
        name, colon, value = declaration.partition(":")
        if colon:
            merged[name.strip().lower()] = value.strip()
    return merged


def _measure(token: str, whole: float, what: str) -> float:
    """A number, or a percentage of `whole`, clamped to 0..`whole`."""
    percent = token.endswith("%")
    number = token[:-1] if percent else token
    if not _NUMBER.match(number):
        raise SvgGradientError(f"{what} is {token!r}, not a number")
    value = float(number) * whole / 100.0 if percent else float(number)
    return min(max(value, 0.0), whole)


def parse_colour(text: str) -> tuple:
    """`(r, g, b, a)` as levels 0..255 and alpha 0..1 for a CSS colour, or
    `SvgGradientError` saying why it has none."""
    token = text.strip().lower()
    if token in ("currentcolor", "inherit"):
        raise SvgGradientError(f"a stop's colour is {token}, which needs the drawing around it")
    if token == "transparent":
        return (0.0, 0.0, 0.0, 0.0)
    if token in NAMED_COLOURS:
        token = f"#{NAMED_COLOURS[token]:06x}"
    if _HEX.match(token):
        digits = token[1:]
        if len(digits) == 3:
            digits = "".join(digit * 2 for digit in digits)
        return (*(float(int(digits[k : k + 2], 16)) for k in (0, 2, 4)), 1.0)
    function = _FUNCTION.match(token)
    if function:
        parts = function.group(1).replace(",", " ").replace("/", " ").split()
        if len(parts) in (3, 4):
            channels = [_measure(part, 255.0, "a colour channel") for part in parts[:3]]
            alpha = _measure(parts[3], 1.0, "a colour's alpha") if len(parts) == 4 else 1.0
            return (*channels, alpha)
    raise SvgGradientError(f"a stop's colour is {text.strip()!r}, which this cannot read")


@dataclass
class _Gradient:
    """One gradient element, as the file has it."""

    identifier: str
    reference: str
    interpolation: str
    stops: list = field(default_factory=list)


class _Reader:
    def __init__(self) -> None:
        self.gradients: list[_Gradient] = []
        self._stack: list[str] = []

    def start(self, name, attributes) -> None:
        local = _local(name)
        parent = self._stack[-1] if self._stack else None
        self._stack.append(local)
        if parent is None and local != "svg":
            raise guarded_xml.XmlRefused(f"the root element is {name!r}, not 'svg'")
        if local in _GRADIENTS:
            properties = _properties(attributes)
            blend = properties.get("color-interpolation", "").strip()
            self.gradients.append(
                _Gradient(
                    properties.get("id", ""),
                    properties.get("href", "").strip(),
                    INTERP_LINEAR if blend == "linearRGB" else INTERP_SRGB,
                )
            )
        elif local == "stop" and parent in _GRADIENTS:
            self.gradients[-1].stops.append(_properties(attributes))

    def end(self, _name) -> None:
        self._stack.pop()


def _reached_stops(gradient: _Gradient, by_id: dict) -> list:
    """The raw stops `gradient` paints with: its own, else those its `href`
    chain reaches, or [] when the chain ends with none."""
    seen = [gradient]
    current = gradient
    while not current.stops and current.reference:
        reference = current.reference
        if not reference.startswith("#"):
            raise SvgGradientError(f"it takes its stops from another file, {reference!r}")
        target = by_id.get(reference[1:])
        if target is None:
            raise SvgGradientError(f"it refers to {reference!r}, which the file does not hold")
        if any(target is visited for visited in seen):
            raise SvgGradientError(f"its {reference!r} reference leads back to itself")
        if len(seen) > MAX_REFERENCES:
            raise SvgGradientError(f"it follows more than {MAX_REFERENCES} references")
        seen.append(target)
        current = target
    return current.stops


def _placed_stops(raw: list) -> list:
    """Each raw stop as `(position 0..255, (r, g, b, a levels))`, offsets
    held monotonic."""
    placed = []
    floor = 0.0
    for properties in raw:
        floor = max(floor, _measure(properties.get("offset", "0").strip(), 1.0, "an offset"))
        red, green, blue, alpha = parse_colour(properties.get("stop-color", "black"))
        opacity = _measure(properties.get("stop-opacity", "1").strip(), 1.0, "an opacity")
        placed.append((floor * 255.0, (red, green, blue, alpha * opacity * 255.0)))
    return placed


def _blend_at(start: float, end: float, left, right, interpolation: str):
    """The colours between two stops as an SVG draws them: alpha and colour
    separately, the colour in sRGB or linear light."""
    left, right = np.array(left), np.array(right)

    def colour_at(samples: np.ndarray) -> np.ndarray:
        t = ((np.asarray(samples, dtype=np.float64) - start) / (end - start))[:, None]
        rgba = left + (right - left) * t
        if interpolation == INTERP_LINEAR:
            near, far = srgb_to_linear(left[:3]), srgb_to_linear(right[:3])
            rgba[:, :3] = linear_to_srgb(near + (far - near) * t)
        return rgba

    return colour_at


def _end_stop(stop: tuple) -> tuple:
    position, rgba = stop
    return ((position, tuple(int(channel) for channel in np.rint(rgba))),)


def _ramp(placed: list, interpolation: str):
    """The stop list `placed` draws. Its first and last stops are joined on
    either side, so a hard step at either end keeps the colour an SVG pads
    with beyond it, and a list that comes to one colour is flat."""
    runs = [
        fit_segment(
            _blend_at(start, end, left, right, interpolation),
            start,
            end,
            interpolation=interpolation,
        )
        for (start, left), (end, right) in zip(placed, placed[1:])
        if start < end
    ]
    stops = joined_stops((_end_stop(placed[0]), *runs, _end_stop(placed[-1])))
    if len(stops) == 1:
        return canonical_stops(((0, stops[0][1]), (255, stops[0][1])))
    return stops


def _preset_values(gradient: _Gradient, raw: list) -> dict:
    stops = _ramp(_placed_stops(raw), gradient.interpolation)
    if len(stops) > MAX_STOPS:
        raise SvgGradientError(
            f"it needs {len(stops)} stops, and a gradient here holds at most {MAX_STOPS}"
        )
    return stops_preset(stops, gradient.interpolation)


def read_svg_gradients_bytes(data: bytes, stem: str) -> tuple[list, list]:
    """`(presets, refused)` for the gradients `data` holds: `presets` a list
    of `(name, values)`, `refused` a list of `(name, reason)` for those it
    could not use. Named `stem`, plus ` - <id>` when the file gives more
    than one. Raises `SvgGradientError` when nothing in it can be used."""
    if len(data) > MAX_BYTES:
        raise SvgGradientError(f"the file is over {MAX_BYTES // 1024 // 1024} MB, too large")
    reader = _Reader()
    try:
        guarded_xml.parse(data, reader.start, reader.end, external_dtd=True)
    except guarded_xml.XmlRefused as exc:
        raise SvgGradientError(str(exc)) from exc
    by_id = {g.identifier: g for g in reversed(reader.gradients) if g.identifier}
    usable: dict = {}
    refused: list = []
    if len(reader.gradients) > MAX_GRADIENTS:
        refused.append(
            (stem, f"only its first {MAX_GRADIENTS} of {len(reader.gradients)} gradients were read")
        )
    for number, gradient in enumerate(reader.gradients[:MAX_GRADIENTS], start=1):
        label = gradient.identifier or str(number)
        try:
            raw = _reached_stops(gradient, by_id)
            if not raw:
                continue
            values = _preset_values(gradient, raw)
        except SvgGradientError as exc:
            refused.append((f"{stem} - {label}", str(exc)))
            continue
        usable.setdefault((values["gradient"], values["interpolation"]), (label, values))
    if not usable:
        if refused:
            raise SvgGradientError(refused[0][1])
        raise SvgGradientError("the file holds no gradients with stops")
    chosen = list(usable.values())
    if len(chosen) == 1:
        return [(stem, chosen[0][1])], refused
    return [(f"{stem} - {label}", values) for label, values in chosen], refused


def read_svg_gradients(path) -> tuple[list, list]:
    """`read_svg_gradients_bytes` for the file at `path`, named by its stem.
    Raises `OSError` for a file that cannot be read."""
    path = Path(path)
    with path.open("rb") as handle:
        data = handle.read(MAX_BYTES + 1)
    return read_svg_gradients_bytes(data, path.stem)


__all__ = [
    "MAX_BYTES",
    "MAX_GRADIENTS",
    "MAX_REFERENCES",
    "NAMED_COLOURS",
    "SvgGradientError",
    "parse_colour",
    "read_svg_gradients",
    "read_svg_gradients_bytes",
]
