"""White Balance: linear-light channel gains and their neutral-point inverse."""

from math import log2

from daubed.core.options import FloatOption
from daubed.core.photo_corrections import LINEAR_LEVELS, LUMA_WEIGHTS, gain_tables
from daubed.ops.base import CATEGORY_COLOUR
from daubed.ops.palette_space import lut_transform, unchanged
from daubed.ops.photo_adjustments import _PhotoAdjustment

_AXES = (
    FloatOption("temperature", "Temperature", -2, 2, 0, decimals=3, step=0.05, slider=True,
                tip="Relative correction, not Kelvin. Raise for warmer colours."),
    FloatOption("tint", "Tint", -2, 2, 0, decimals=3, step=0.05, slider=True,
                tip="Raise for more magenta, lower for more green."),
)


def neutral_values(rgba: tuple[int, int, int, int]) -> dict[str, float]:
    """Solve against the original pixel, or raise ValueError with a refusal.

    In log space, Temperature brings red and blue together at their mean,
    and Tint moves green to that same point. Gain normalization is common
    to the three channels and so does not affect the solution.
    """
    red, green, blue, alpha = rgba
    if alpha == 0:
        raise ValueError("That pixel is transparent.")
    if min(red, green, blue) < 16:
        raise ValueError("A channel is too dark. Pick a midtone.")
    if max(red, green, blue) >= 250:
        raise ValueError("A channel is too bright. Pick a midtone.")
    r, g, b = (log2(LINEAR_LEVELS[code]) for code in (red, green, blue))
    temperature = (b - r) / 2
    tint = g - (r + b) / 2
    values = {}
    for axis, value in zip(_AXES, (temperature, tint)):
        if not axis.minimum <= value <= axis.maximum:
            raise ValueError("Correction out of range. Pick a less saturated pixel.")
        values[axis.name] = axis.clamp(value)
    return values


class WhiteBalanceOperation(_PhotoAdjustment):
    name = dialog = "white_balance"
    icon = "adjust-white-balance"
    title = "White Balance..."
    category = CATEGORY_COLOUR
    status_tip = (
        "Correct a colour cast with relative Temperature and Tint, or pick a neutral midtone."
    )
    _schema = _AXES

    def _transform(self, temperature, tint):
        if temperature == tint == 0:
            return unchanged
        gains = (2**temperature, 2**(-tint), 2**(-temperature))
        # An originally gray pixel keeps its luminance until a channel clips.
        luma = sum(gain * weight for gain, weight in zip(gains, LUMA_WEIGHTS))
        return lut_transform(gain_tables(tuple(gain / luma for gain in gains)))
