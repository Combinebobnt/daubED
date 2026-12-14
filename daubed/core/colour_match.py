"""Colour tolerance: which pixels count as "close enough" to a seed colour.

One definition of tolerance for the program. Colour to Transparency's key
reads `tolerance_to_limit` from here, and the wand, the fill and Recolour read
the whole matcher, so a percentage on one control means the same channel steps
as on another.

**Combined mode is Chebyshev over RGBA**: a pixel matches when
`max(|dR|, |dG|, |dB|, |dA|) <= limit`, with `limit = tolerance_to_limit(percent)`.
That is the colour key's metric with alpha added. The key ignores alpha on
purpose (it writes alpha), but a wand has to be able to tell an antialiased
edge from the solid body it fringes, and alpha is the only channel that
differs between them.

**Per-channel mode compares Hue, Saturation, Value and Alpha separately**, each
against its own 0 to 100 % limit, and a pixel matches when every channel is
within its limit:

- Hue is circular, so 350 and 10 degrees are 20 apart, and 100 % is half a
  turn (180 degrees), which ignores hue entirely.
- Saturation is a fraction of its 0..1 range.
- Value and Alpha are channel steps through `tolerance_to_limit`, the combined
  bar's unit, so their boundaries are integer-exact.

**A grey has no hue**, and `rgb_to_hsv` reports 0 for one, which would make
every grey look red. So two greys match on hue, and a grey and a coloured
pixel do not, unless the Hue limit is 100 %. "Similar hue" on a red then does
not drag in every grey, and a grey seed with a tight hue limit selects greys.
A near-grey keeps its (noisy) hue, and since the limits must all hold, widening
Saturation cannot let a hue the Hue limit refuses back in: Hue 100 % with a
tight Saturation limit is what picks up JPEG-noisy greys.

**Always against the seed, never neighbour to neighbour.** A neighbour-relative
match walks a smooth gradient one small step at a time until it has crossed
the whole image; a seed-relative one cannot.

**Tolerance 0 is not routed through here.** `MatchSpec.is_exact` says when a
caller should keep its own exact comparison instead. On an indexed image that
compares indices, and two palette entries that are literal duplicates are
still different indices, which a colour metric at limit 0 would join.

**Truecolour runs in row bands**, so the float32 temporaries of the
per-channel path stay a few megabytes on a 5000x5000 layer rather than
several hundred. The bands run on `core/bands.py`'s per-call pool, each
writing its own rows of one output: measured on a 5000x5000 layer, that took
a per-channel click with every limit active from 1.2 s to under half that,
where caching the HSV planes would have held 300 MB per layer instead.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from daubed.core.bands import run_bands
from daubed.core.hsv import rgb_to_hsv

#: The range every tolerance percentage is clamped into.
PERCENT_RANGE = (0, 100)

#: `MatchSpec.mode` values.
MODE_COMBINED = "combined"
MODE_PER_CHANNEL = "per_channel"

#: Rows per band on a truecolour layer. At 5000 pixels wide one float32
#: plane of a band is 5 MB.
BAND_ROWS = 256

#: Slack on the float comparisons (hue, saturation), so a difference that is
#: exactly the limit is not lost to float32 rounding. It may admit a difference
#: up to 1e-6 past the limit, far below what one channel step changes.
_FLOAT_SLACK = 1e-6


def _percent(value) -> int:
    return max(PERCENT_RANGE[0], min(PERCENT_RANGE[1], int(value)))


def tolerance_to_limit(percent) -> int:
    """`percent` (0 to 100) as a per-channel limit in steps (0 to 255),
    rounded half up in integers so no boundary is left to float rounding."""
    return (_percent(percent) * 255 + 50) // 100


@dataclass(frozen=True)
class MatchSpec:
    """How close a pixel has to be to the seed, as plain percentages.

    `tolerance` applies in combined mode and the four channel limits in
    per-channel mode; whichever mode is not selected is carried but unread.
    """

    mode: str = MODE_COMBINED
    tolerance: int = 0
    hue: int = 0
    saturation: int = 0
    value: int = 0
    alpha: int = 0

    def __post_init__(self) -> None:
        if self.mode not in (MODE_COMBINED, MODE_PER_CHANNEL):
            raise ValueError(f"unknown match mode {self.mode!r}")

    @classmethod
    def exact(cls) -> MatchSpec:
        """Tolerance 0, combined: equality."""
        return cls()

    @property
    def is_exact(self) -> bool:
        """Whether every limit in force is 0, so the caller's own exact
        comparison applies rather than a colour metric. See the module
        docstring for why the two differ on an indexed image."""
        if self.mode == MODE_PER_CHANNEL:
            return not any(
                _percent(limit)
                for limit in (self.hue, self.saturation, self.value, self.alpha)
            )
        return _percent(self.tolerance) == 0


def within_rgba(rgba: np.ndarray, seed, spec: MatchSpec) -> np.ndarray:
    """Which pixels of `rgba` (`(..., 4)` uint8, straight alpha) are within
    `spec` of `seed` (four 0..255 components), as a bool array of
    `rgba.shape[:-1]`.

    Pure colour distance: no exact-path routing and no alpha-mode widening,
    both of which are the caller's (see `core/region.py`'s `matching_value`).
    """
    seed = np.asarray(tuple(seed)[:4], dtype=np.uint8).reshape(1, 4)
    match = _within_combined if spec.mode == MODE_COMBINED else _within_per_channel
    if rgba.ndim != 3 or rgba.shape[0] <= BAND_ROWS:
        return match(rgba, seed, spec)
    out = np.empty(rgba.shape[:-1], dtype=bool)

    def band(top: int, bottom: int) -> None:
        out[top:bottom] = match(rgba[top:bottom], seed, spec)

    height = rgba.shape[0]
    bands = [(top, min(top + BAND_ROWS, height)) for top in range(0, height, BAND_ROWS)]
    run_bands(band, bands, lambda _top, _bottom: None)
    return out


def _within_combined(rgba: np.ndarray, seed: np.ndarray, spec: MatchSpec) -> np.ndarray:
    """Chebyshev over RGBA. Signed so `uint8` cannot wrap, as `key_mask`."""
    limit = tolerance_to_limit(spec.tolerance)
    difference = np.abs(rgba.astype(np.int16) - seed[0].astype(np.int16))
    return difference.max(axis=-1) <= limit


def _within_per_channel(
    rgba: np.ndarray, seed: np.ndarray, spec: MatchSpec
) -> np.ndarray:
    """Hue, Saturation, Value and Alpha, each within its own limit."""
    alpha_limit = tolerance_to_limit(spec.alpha)
    value_limit = tolerance_to_limit(spec.value)
    seed16 = seed[0].astype(np.int16)

    ok = np.abs(rgba[..., 3].astype(np.int16) - seed16[3]) <= alpha_limit
    if value_limit < 255:
        value = rgba[..., :3].max(axis=-1).astype(np.int16)
        ok &= np.abs(value - seed16[:3].max()) <= value_limit

    hue_percent = _percent(spec.hue)
    saturation_percent = _percent(spec.saturation)
    if hue_percent >= 100 and saturation_percent >= 100:
        return ok  # neither needs HSV, the expensive part

    # Seed and pixels through one conversion, in one dtype, so the seed's own
    # pixel lands on exactly the seed's numbers and matches itself at limit 0.
    hue, saturation, _ = rgb_to_hsv(rgba[..., :3].astype(np.float32) / np.float32(255))
    seed_hue, seed_saturation, _ = rgb_to_hsv(
        seed[..., :3].astype(np.float32) / np.float32(255)
    )

    if saturation_percent < 100:
        limit = np.float32(saturation_percent / 100 + _FLOAT_SLACK)
        ok &= np.abs(saturation - seed_saturation[0]) <= limit

    if hue_percent < 100:
        # 100 % is half a turn, the farthest two hues can be.
        limit = np.float32(hue_percent / 200 + _FLOAT_SLACK)
        apart = np.abs(hue - seed_hue[0])
        apart = np.minimum(apart, np.float32(1) - apart)
        grey = saturation == 0
        if seed_saturation[0] == 0:
            ok &= grey
        else:
            ok &= ~grey & (apart <= limit)
    return ok


__all__ = [
    "BAND_ROWS",
    "MODE_COMBINED",
    "MODE_PER_CHANNEL",
    "MatchSpec",
    "PERCENT_RANGE",
    "tolerance_to_limit",
    "within_rgba",
]
