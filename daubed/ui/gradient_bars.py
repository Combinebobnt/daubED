"""Gradient bars for slider-bearing options (`IntOption.slider`/`.gradient`).

**One rule for every bar: it shows what a single reference colour becomes as
that knob sweeps its declared range, computed by calling the operation's own
function.** No bar is drawn by hand and no bar can drift from the maths it
illustrates, because it *is* the maths: the Hue/Saturation bars call
`core.palette_ops.hsl_shift_rgb`, the same routine the Hue/Saturation
operation and Recolour Entries both use, and the brightness/contrast bars call
`ops.brightness_contrast.adjust` directly.

**Some bars are live: they read the dialog's other values, never their own
slider's or a sibling slider's** (`LIVE_GRADIENTS`). Color Balance's
reference grey follows its Range (mid grey under the Simple method) and
passes Method and Preserve luminosity through, Hue / Saturation's
Saturation and Lightness bars follow its Method, Sepia's Intensity bar
follows its Method, and
Tint's bar ends at the chosen colour, while each holds every other slider at
its neutral value so a bar never shifts under the handle being dragged.

**The hue and saturation family sweeps a colour; brightness and contrast
sweep a grey.** Those two knobs act on every channel alike, so a coloured
reference only tinted their bars (read as a red slider) without showing
anything the operation does. Each has its own neutral reference below, and
so do Color Balance, Tint, Sepia and Darken: a coloured reference there would
read as "this slider is about red" rather than as what the knob does.

**`ui/`, not `core/`.** This module imports only `numpy` and
`daubed.core.palette_ops` at module scope, so its tests need no `qapp`
fixture wherever it lives; `core/`'s stated job is the document model, and a
list of colours a groove sweeps through is presentation. The repo already
puts this kind of thing in `ui/`: `colours_panel.slider_gradient_stops` always
has.

**Every `daubed.ops` function is imported function-locally**, inside its own
ramp helper below, to keep this module's top-level imports at numpy plus
`core.palette_ops`. `daubed/ops/__init__.py` imports every
operation at package import, so a module-level
`from daubed.ops.brightness_contrast import adjust` would make importing this
module (and so `colours_panel`, which imports `slider_gradient_css` from it)
pull in the whole `ops` package, a dependency a colour dock panel does not
have today. Same pattern as `MainWindow`'s local `daubed.ops` imports. Do
not duplicate an operation's formula to dodge the import: the whole point is
that the bar is the operation.
"""

from __future__ import annotations

import colorsys

import numpy as np

from daubed.core.palette_ops import colorize_rgb, hsl_shift_rgb

#: The colour every hue, saturation, lightness and midtones bar sweeps from (brightness
#: and contrast have grey references of their own, further down).
#: `colorsys.rgb_to_hls` on this triple is
#: HLS(0 deg, L=0.500, S=0.498): a ±100 percentage-point delta spans the
#: entire 0..1 saturation and lightness axis, so any reference clips at one
#: end or both, and the midpoint makes the two clipped regions equal and as
#: small as possible.
#:
#: **The plateau boundary index in the saturation/lightness ramps depends on
#: this exact value.** At S = 127/255 = 0.498, a -50 delta lands at -0.002 and
#: clamps, which is what makes stop 3 (delta -50, at 13 stops over ±100) the
#: first grey/black stop. A slightly more saturated reference would not clamp
#: there and the boundary index would move.
REFERENCE_RGB = (191, 64, 64)

#: Stops sampled per bar. **Must stay odd**: on a range symmetric about 0 an
#: even count puts no stop at delta 0, so the reference colour never appears
#: on its own bar and the centre becomes an interpolation of its neighbours
#: instead of the exact reference. (Contrast's -100..400 has no stop at 0
#: either way; its bar is linear, so that interpolation is exact.) 13 also
#: gives 30-degree hue steps, finer than `colours_panel`'s 60, which matters
#: because `qlineargradient` interpolates in RGB and the true hue path is not
#: a straight RGB line.
RAMP_STOPS = 13

#: `REFERENCE_RGB`'s own hue and saturation, the values named in its comment
#: above (HLS 0 deg, S = 0.498). The two absolute bars hold one knob at the
#: reference's own value while the other sweeps, so each still pictures what
#: the reference colour becomes rather than an unrelated starting point.
REFERENCE_HUE = 0
REFERENCE_SATURATION = 50

#: Mid-grey, the reference for every bar whose knob moves a colour toward
#: something (Tint, Sepia, Darken) rather than around the hue circle.
GREY_REFERENCE_RGB = (128, 128, 128)

#: The brightness bar's reference: mid-grey, so a ±100 shift runs 28..228.
#: A wider range shows mid-grey clipping to black and white at its ends.
BRIGHTNESS_REFERENCE_RGB = GREY_REFERENCE_RGB


def _contrast_reference_rgb(maximum: int) -> tuple[int, int, int]:
    """The contrast bar's reference: a light grey (contrast pivots on
    mid-grey, whose own ramp is flat) chosen so the bar's top stop lands just
    under white. Gives 191 for +100, which runs 128 (flattened) to 254."""
    grey = 128 + int(127 / (1.0 + max(maximum, 0) / 100.0))
    return (grey, grey, grey)


#: Color Balance's reference grey per Range. Each range's tone mask leaves
#: the other two ranges' greys almost untouched, so one fixed grey would draw
#: a flat bar for two ranges out of three. These three sit where their own
#: mask weighs most and are symmetric about mid-grey: the weights are 0.828
#: shadows at L=64, 1.0 midtones at L=128 and 0.828 highlights at L=191.
COLOR_BALANCE_REFERENCES = {
    "shadows": (64, 64, 64),
    "midtones": (128, 128, 128),
    "highlights": (191, 191, 191),
}

#: The bars a dialog re-asks for on every edit, because they read the
#: dialog's other values. Every other bar is computed once, from its
#: operation's defaults.
LIVE_GRADIENTS = frozenset(
    {
        "color-balance-cyan-red",
        "color-balance-magenta-green",
        "color-balance-yellow-blue",
        "lightness-delta",
        "saturation-delta",
        "sepia-intensity",
        "tint-amount",
    }
)


def _linspace(minimum: float, maximum: float, count: int) -> list[float]:
    if count == 1:
        return [minimum]
    step = (maximum - minimum) / (count - 1)
    return [minimum + step * i for i in range(count)]


def _reference_array(rgb: tuple[int, int, int] = REFERENCE_RGB) -> np.ndarray:
    return np.array([[rgb]], dtype=np.uint8)


def _rgb_tuple(pixel: np.ndarray) -> tuple[int, int, int]:
    return (int(pixel[0, 0, 0]), int(pixel[0, 0, 1]), int(pixel[0, 0, 2]))


#: One bar's stops, left to right.
Stops = list[tuple[int, int, int]]


def _hue_ramp(minimum: int, maximum: int, _values: dict) -> Stops:
    reference = _reference_array()
    return [
        _rgb_tuple(hsl_shift_rgb(reference, hue=delta))
        for delta in _linspace(minimum, maximum, RAMP_STOPS)
    ]


def _hue_saturation_method(values: dict) -> str:
    from daubed.ops.hue_saturation import method_of

    return method_of(values)


def _saturation_ramp(minimum: int, maximum: int, values: dict) -> Stops:
    reference = _reference_array()
    method = _hue_saturation_method(values)
    return [
        _rgb_tuple(hsl_shift_rgb(reference, saturation=delta, method=method))
        for delta in _linspace(minimum, maximum, RAMP_STOPS)
    ]


def _lightness_ramp(minimum: int, maximum: int, values: dict) -> Stops:
    reference = _reference_array()
    method = _hue_saturation_method(values)
    return [
        _rgb_tuple(hsl_shift_rgb(reference, lightness=delta, method=method))
        for delta in _linspace(minimum, maximum, RAMP_STOPS)
    ]


def _midtones_ramp(minimum: int, maximum: int, _values: dict) -> Stops:
    reference = _reference_array()
    return [
        _rgb_tuple(hsl_shift_rgb(reference, midtones=delta))
        for delta in _linspace(minimum, maximum, RAMP_STOPS)
    ]


def _hue_absolute_ramp(minimum: int, maximum: int, _values: dict) -> Stops:
    reference = _reference_array()
    return [
        _rgb_tuple(colorize_rgb(reference, hue=hue, saturation=REFERENCE_SATURATION))
        for hue in _linspace(minimum, maximum, RAMP_STOPS)
    ]


def _saturation_absolute_ramp(minimum: int, maximum: int, _values: dict) -> Stops:
    reference = _reference_array()
    return [
        _rgb_tuple(colorize_rgb(reference, hue=REFERENCE_HUE, saturation=saturation))
        for saturation in _linspace(minimum, maximum, RAMP_STOPS)
    ]


def _brightness_ramp(minimum: int, maximum: int, _values: dict) -> Stops:
    # Local import: see the module docstring on why ops stay out of the
    # top-level import list.
    from daubed.ops.brightness_contrast import adjust

    reference = _reference_array(BRIGHTNESS_REFERENCE_RGB)
    return [
        _rgb_tuple(adjust(reference, int(round(delta)), 0))
        for delta in _linspace(minimum, maximum, RAMP_STOPS)
    ]


def _contrast_ramp(minimum: int, maximum: int, _values: dict) -> Stops:
    # Local import: see the module docstring on why ops stay out of the
    # top-level import list.
    from daubed.ops.brightness_contrast import adjust

    reference = _reference_array(_contrast_reference_rgb(maximum))
    return [
        _rgb_tuple(adjust(reference, 0, int(round(delta))))
        for delta in _linspace(minimum, maximum, RAMP_STOPS)
    ]


def _color_balance_ramp(axis: str):
    """The builder for one Color Balance axis: Method and Preserve luminosity
    are passed through, the reference grey follows Range (mid grey under
    Simple, which shifts every tone alike), and the other two axes stay at 0
    whatever the dialog holds for them."""

    def build(minimum: int, maximum: int, values: dict) -> Stops:
        from daubed.ops.color_balance import (
            DEFAULT_METHOD,
            DEFAULT_PRESERVE_LUMINOSITY,
            DEFAULT_RANGE,
            METHOD_SIMPLE,
            transform,
        )
        from daubed.ops.palette_space import unchanged

        method = str(values.get("method", DEFAULT_METHOD))
        tone_range = str(values.get("range", DEFAULT_RANGE))
        settings = {
            "method": method,
            "range": tone_range,
            "preserve_luminosity": values.get(
                "preserve_luminosity", DEFAULT_PRESERVE_LUMINOSITY
            ),
        }
        grey = (
            GREY_REFERENCE_RGB
            if method == METHOD_SIMPLE
            else COLOR_BALANCE_REFERENCES[tone_range]
        )
        reference = _reference_array(grey)
        stops = []
        for delta in _linspace(minimum, maximum, RAMP_STOPS):
            step = transform({**settings, axis: int(round(delta))})
            # Delta 0 is `unchanged`, the op's own "records nothing" answer.
            stops.append(_rgb_tuple(reference if step is unchanged else step(reference)))
        return stops

    return build


def _tint_ramp(minimum: int, maximum: int, values: dict) -> Stops:
    from daubed.ops.tint import DEFAULT_COLOUR, adjust

    colour = values.get("colour", DEFAULT_COLOUR)
    reference = _reference_array(GREY_REFERENCE_RGB)
    return [
        _rgb_tuple(adjust(reference, colour, int(round(amount))))
        for amount in _linspace(minimum, maximum, RAMP_STOPS)
    ]


def _sepia_ramp(minimum: int, maximum: int, values: dict) -> Stops:
    from daubed.ops.sepia import adjust, method_of

    method = method_of(values)
    reference = _reference_array(GREY_REFERENCE_RGB)
    return [
        _rgb_tuple(adjust(reference, int(round(intensity)), method))
        for intensity in _linspace(minimum, maximum, RAMP_STOPS)
    ]


def _darken_ramp(minimum: int, maximum: int, _values: dict) -> Stops:
    from daubed.ops.outline import darkened

    reference = _reference_array(GREY_REFERENCE_RGB)
    return [
        _rgb_tuple(darkened(reference, int(round(darken))))
        for darken in _linspace(minimum, maximum, RAMP_STOPS)
    ]


#: One ramp builder per `core.options.GRADIENT_NAMES` entry. A name declared
#: there with no builder here would render as a plain groove and read as the
#: flag not working; `tests/test_gradient_bars.py` pins the two sets equal.
_RAMP_BUILDERS = {
    "hue-delta": _hue_ramp,
    "saturation-delta": _saturation_ramp,
    "lightness-delta": _lightness_ramp,
    "midtones-delta": _midtones_ramp,
    "brightness-delta": _brightness_ramp,
    "contrast-delta": _contrast_ramp,
    "hue-absolute": _hue_absolute_ramp,
    "saturation-absolute": _saturation_absolute_ramp,
    "color-balance-cyan-red": _color_balance_ramp("cyan_red"),
    "color-balance-magenta-green": _color_balance_ramp("magenta_green"),
    "color-balance-yellow-blue": _color_balance_ramp("yellow_blue"),
    "tint-amount": _tint_ramp,
    "sepia-intensity": _sepia_ramp,
    "darken": _darken_ramp,
}


def ramp_stops(name: str, minimum: int, maximum: int, values: dict | None = None) -> Stops:
    """The `RAMP_STOPS` colours a `name` gradient bar sweeps through as its
    option ranges from `minimum` to `maximum`, computed by calling the
    operation's own function over that bar's reference (`REFERENCE_RGB`, or
    a grey for the knobs that act on every channel alike).

    `values` is the dialog's current option values, read only by a
    `LIVE_GRADIENTS` bar; a missing key falls back to the operation's own
    default, so a bar built with none shows the defaults."""
    return _RAMP_BUILDERS[name](minimum, maximum, values or {})


def _hls_rgb(hue: float, lightness: float, saturation: float) -> tuple[int, int, int]:
    red, green, blue = colorsys.hls_to_rgb((hue % 360.0) / 360.0, lightness, saturation)
    return (round(red * 255), round(green * 255), round(blue * 255))


def aim_target_stops(name: str, hue: float) -> Stops:
    """The bar behind an Aim row target: the colour that figure names.

    Hue is the full wheel at full chroma and mid lightness, red at both ends
    to show the wrap. Saturation runs grey to `hue` at mid lightness, where
    HLS saturation equals chroma (the figure the row reads), so each stop is
    the exact colour of its value. Lightness runs black through `hue` at full
    chroma to white. Only the Hue target moves the other two bars.

    Not a `_RAMP_BUILDERS` entry: those picture an operation's knob sweeping
    a reference colour, and a target is not a knob.
    """
    positions = _linspace(0.0, 1.0, RAMP_STOPS)
    if name == "hue":
        return [_hls_rgb(360.0 * t, 0.5, 1.0) for t in positions]
    if name == "saturation":
        return [_hls_rgb(hue, 0.5, t) for t in positions]
    if name == "lightness":
        return [_hls_rgb(hue, t, 1.0) for t in positions]
    raise KeyError(name)


def slider_gradient_css(colors: list[tuple[int, int, int]]) -> str:
    """A `QSlider` stylesheet painting `colors` as an even gradient groove.

    Moved here from `colours_panel.py` unchanged: the groove alone
    (`background` on the widget itself) is not enough, since Fusion draws the
    groove *and* the handle from one shared stylesheet, so styling only the
    groove leaves the handle unstyled and, on some Qt builds, invisible
    against it. Both sub-controls are set together, with a plain,
    colour-independent handle so it stays visible over any gradient.
    """
    last = len(colors) - 1
    stops = ", ".join(
        f"stop:{i / last:.4g} rgb({red}, {green}, {blue})"
        for i, (red, green, blue) in enumerate(colors)
    )
    return (
        "QSlider::groove:horizontal { height: 6px; border-radius: 3px; "
        f"background: qlineargradient(x1:0, y1:0, x2:1, y2:0, {stops}); }} "
        "QSlider::handle:horizontal { width: 10px; margin: -4px 0; "
        "background: palette(button); border: 1px solid palette(dark); "
        "border-radius: 5px; }"
    )


__all__ = [
    "BRIGHTNESS_REFERENCE_RGB",
    "COLOR_BALANCE_REFERENCES",
    "GREY_REFERENCE_RGB",
    "LIVE_GRADIENTS",
    "RAMP_STOPS",
    "REFERENCE_RGB",
    "aim_target_stops",
    "ramp_stops",
    "slider_gradient_css",
]
