"""Colour words: names for groups of colours, and Colour range regions fitted
to the colours an image actually holds.

**Words are a table, not a parser.** `WORDS` holds each word's nominal
criterion (where to look for it) and, for a colour word, the colour it
stands for as a destination. The six primaries reuse Hue / Saturation's
`DEFAULT_RANGE_BOUNDS`, so "Reds" means the same thing in both places. The
nominal criteria are soft and overlap by design.

**`classify` is the partition**, hard-edged: one colour, one family and one
tier, from its own three figures, so a census has no ties and no colour is
counted twice. Every band includes its lower bound and excludes its upper.
Brown and orange share a hue range and differ only in lightness, so a
family is a region of all three figures, not a hue alone.

**A word is fitted to the image before it becomes a region** (`fitted`).
The core is the extent of the colours the node actually holds; every
falloff starts at its nominal width and is cut back to half the distance
to the nearest colour of another node. A region's weight is the product of
its three figures' weights, so a colour is kept out once it weighs 0 in
any one of them: each other colour cuts only the figure it sits furthest
outside in, measured in nominal falloffs. Cutting only along hue would
leave a neighbour that differs in two figures at a product of two partial
weights (a dark brown beside dark reds kept about 0.13).

The figures are `target_solve.measure`'s: hue in degrees, saturation as
chroma (max minus min channel) and HLS lightness, both percent, the ones a
region's bands read.

Qt-free, like the rest of `core/`.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from daubed.core.palette_ops import (
    ANY_BAND,
    DEFAULT_RANGE_BOUNDS,
    BandBounds,
    HueRangeBounds,
    measure_colours,
    range_weights,
)
from daubed.core.recolour_regions import KIND_COLOUR, Region
from daubed.core.target_solve import POOL_STEP, Samples, measure

#: Every family `classify` returns, in hue order with the greys last.
FAMILIES = (
    "reds", "oranges", "browns", "yellows", "greens", "cyans",
    "blues", "purples", "magentas", "pinks", "greys",
)
GREYS = "greys"

BLACK, DARK, PLAIN, LIGHT, WHITE = "black", "dark", "plain", "light", "white"
#: Every tier, darkest first. Only the greys have black and white.
TIERS = (BLACK, DARK, PLAIN, LIGHT, WHITE)

COLOUR, MODIFIER = "colour", "modifier"

#: Chroma (percent) below which a colour is a grey.
GREY_CHROMA = 10.0
#: A fitted band's nominal falloff before neighbours cut it back.
BAND_FALLOFF = 10.0
#: The narrowest a fitted falloff gets, in degrees or percent. Continuous
#: tone leaves no gap between groups, and a falloff of nothing there is a
#: hard edge in the middle of a gradient.
FALLOFF_FLOOR = 2.0
#: A colour of another node weighing more than this is reported as reached.
REACH_NOTED = 0.01


@dataclass(frozen=True)
class Word:
    """One colour or modifier word: its nominal criterion as a Colour range
    region, and for a colour word the colour it names as a destination."""

    name: str
    kind: str
    criterion: Region
    target: tuple[int, int, int] | None = None


def _colour(hue=None, saturation=ANY_BAND, lightness=ANY_BAND) -> Region:
    return Region(KIND_COLOUR, hue=hue, saturation=saturation, lightness=lightness)


def _hue(start, end, falloff=15) -> HueRangeBounds:
    return HueRangeBounds(start, end, falloff, falloff)


_GREY_BAND = BandBounds(0, GREY_CHROMA, 0, BAND_FALLOFF)

#: Destinations sit mid-tier (lightness 50, chroma 60 for the primaries), and
#: black and white at lightness 8 and 94 rather than 0 and 100, so shading
#: survives the move.
WORDS = {word.name: word for word in (
    Word("reds", COLOUR, _colour(DEFAULT_RANGE_BOUNDS["reds"]), (204, 51, 51)),
    Word("oranges", COLOUR, _colour(_hue(15, 45)), (204, 128, 51)),
    Word("browns", COLOUR, _colour(_hue(15, 45), lightness=BandBounds(0, 45, 0, BAND_FALLOFF)),
         (153, 102, 51)),
    Word("yellows", COLOUR, _colour(DEFAULT_RANGE_BOUNDS["yellows"]), (204, 204, 51)),
    Word("greens", COLOUR, _colour(DEFAULT_RANGE_BOUNDS["greens"]), (51, 204, 51)),
    Word("cyans", COLOUR, _colour(DEFAULT_RANGE_BOUNDS["cyans"]), (51, 204, 204)),
    Word("blues", COLOUR, _colour(DEFAULT_RANGE_BOUNDS["blues"]), (51, 51, 204)),
    Word("purples", COLOUR, _colour(_hue(255, 285)), (128, 51, 204)),
    Word("magentas", COLOUR, _colour(DEFAULT_RANGE_BOUNDS["magentas"]), (204, 51, 204)),
    Word("pinks", COLOUR, _colour(_hue(315, 345), lightness=BandBounds(55, 100, BAND_FALLOFF, 0)),
         (230, 77, 153)),
    Word("greys", COLOUR, _colour(saturation=_GREY_BAND), (128, 128, 128)),
    Word("blacks", COLOUR, _colour(saturation=_GREY_BAND,
                                   lightness=BandBounds(0, 15, 0, BAND_FALLOFF)), (20, 20, 20)),
    Word("whites", COLOUR, _colour(saturation=_GREY_BAND,
                                   lightness=BandBounds(85, 100, BAND_FALLOFF, 0)),
         (240, 240, 240)),
    Word("shadows", MODIFIER, _colour(lightness=BandBounds(0, 33, 0, BAND_FALLOFF))),
    Word("midtones", MODIFIER, _colour(lightness=BandBounds(33, 66, BAND_FALLOFF, BAND_FALLOFF))),
    Word("highlights", MODIFIER, _colour(lightness=BandBounds(66, 100, BAND_FALLOFF, 0))),
    Word("vivid", MODIFIER, _colour(saturation=BandBounds(60, 100, BAND_FALLOFF, 0))),
    Word("muted", MODIFIER, _colour(saturation=BandBounds(10, 40, BAND_FALLOFF, BAND_FALLOFF))),
)}

#: Rule 4 of `classify`: what a hue is once greys, the warm range and the
#: pink range are settled. Reds take whatever none of these holds.
_HUE_BANDS = (
    (45, 90, "yellows"), (90, 150, "greens"), (150, 210, "cyans"),
    (210, 255, "blues"), (255, 285, "purples"), (285, 315, "magentas"),
)


def _codes(hue, chroma, lightness) -> tuple[np.ndarray, np.ndarray]:
    """`(family, tier)` indices into `FAMILIES` and `TIERS` for each colour."""
    hue = np.mod(np.asarray(hue, dtype=np.float64), 360.0)
    chroma = np.asarray(chroma, dtype=np.float64)
    light = np.asarray(lightness, dtype=np.float64)
    code = FAMILIES.index
    grey = chroma < GREY_CHROMA
    warm = (hue >= 15) & (hue < 45)
    pinkish = (hue >= 315) & (hue < 345)
    conditions = [grey, warm & (light < 45), warm, pinkish & (light > 55),
                  pinkish & (hue < 330), pinkish]
    choices = [code(GREYS), code("browns"), code("oranges"), code("pinks"),
               code("magentas"), code("reds")]
    for low, high, family in _HUE_BANDS:
        conditions.append((hue >= low) & (hue < high))
        choices.append(code(family))
    family = np.select(conditions, choices, default=code("reds"))
    tier = np.where(
        grey,
        np.select([light < 15, light < 35, light < 65, light < 85],
                  [TIERS.index(t) for t in (BLACK, DARK, PLAIN, LIGHT)], TIERS.index(WHITE)),
        np.select([light < 35, light < 65], [TIERS.index(DARK), TIERS.index(PLAIN)],
                  TIERS.index(LIGHT)),
    )
    return family, tier


def classify(hue: float, chroma: float, lightness: float) -> tuple[str, str]:
    """`(family, tier)` of one colour from its hue (degrees), chroma and
    lightness (percent). First rule that matches:

    1. chroma below 10: greys, tiered black below lightness 15, dark to 35,
       plain to 65, light to 85, white above;
    2. hue 15 to 45: browns below lightness 45, else oranges;
    3. hue 315 to 345: pinks above lightness 55, else magentas below hue 330
       and reds from it;
    4. by hue: reds 345 to 15, yellows to 90, greens to 150, cyans to 210,
       blues to 255, purples to 285, magentas to 315.

    Every other family is tiered dark below lightness 35, plain to 65, light
    above."""
    family, tier = _codes(hue, chroma, lightness)
    return FAMILIES[int(family)], TIERS[int(tier)]


def label(family: str, tier: str | None = None, *, plural: bool = True) -> str:
    """"Dark reds" (a region's name), or "dark red" with `plural=False`. No
    tier, or plain, is the family alone; the greys' ends are "Blacks" and
    "Whites"."""
    if family == GREYS and tier in (BLACK, WHITE):
        words = f"{tier}s"
    elif tier in (DARK, LIGHT):
        words = f"{tier} {family}"
    else:
        words = family
    if not plural:
        return words[:-1]
    return words[0].upper() + words[1:]


def _figures(rgb) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return measure(np.asarray(rgb, dtype=np.uint8).reshape(-1, 3))


def name_of(rgb, *, plural: bool = True) -> str:
    """The family and tier name of one colour: `label` of `classify`."""
    hue, chroma, light = (float(v[0]) for v in _figures(rgb))
    return label(*classify(hue, chroma, light), plural=plural)


@dataclass(frozen=True)
class Node:
    """One family, or one tier of a family (`tier` set), in a census: its
    share of the samples' weight and its average colour."""

    family: str
    tier: str | None
    share: float
    colour: tuple[int, int, int]
    children: tuple[Node, ...] = ()

    @property
    def label(self) -> str:
        return label(self.family, self.tier)


def _mean_colour(rgb, weights) -> tuple[int, int, int]:
    mean = (rgb.astype(np.float64) * weights[:, None]).sum(axis=0) / weights.sum()
    return tuple(int(v) for v in np.clip(np.floor(mean + 0.5), 0, 255))


def census(samples: Samples) -> tuple[Node, ...]:
    """The samples' families, largest share first, each with its tiers
    darkest first as children when it has more than one. Every node is
    returned, however small: leaving the slivers out is a display rule."""
    used = samples.weights > 0
    rgb, weights = samples.rgb[used], samples.weights[used]
    if not len(weights):
        return ()
    family, tier = _codes(*_figures(rgb))
    total = float(weights.sum())

    def node(mask, family_name, tier_name, children=()):
        return Node(family_name, tier_name, float(weights[mask].sum()) / total,
                    _mean_colour(rgb[mask], weights[mask]), children)

    nodes = []
    for f in np.unique(family):
        in_family = family == f
        tiers = [t for t in range(len(TIERS)) if np.any(in_family & (tier == t))]
        children = ()
        if len(tiers) > 1:
            children = tuple(node(in_family & (tier == t), FAMILIES[f], TIERS[t]) for t in tiers)
        nodes.append(node(in_family, FAMILIES[f], None, children))
    nodes.sort(key=lambda n: (-n.share, FAMILIES.index(n.family)))
    return tuple(nodes)


@dataclass(frozen=True)
class Fit:
    """A Colour range region fitted to one node, and the `(family, tier)`
    of every other group it still reaches, largest first: colours inside all
    three of its cores (magentas and pinks can interlock that way), or
    within the falloff floor of its edge."""

    region: Region
    also_reaches: tuple[tuple[str, str], ...] = ()


def picked_band(rgb) -> Region:
    """The fixed band Pick from Image sets round one colour when there is
    nothing to fit: hue 15 either side with falloff 15, saturation and
    lightness 20 either side with falloff 10, or the greys' saturation band
    for a colour with no hue."""
    hue, chroma, light = measure_colours(np.asarray(rgb[:3], dtype=np.uint8))

    def band(centre):
        centre = round(centre * 100)
        return BandBounds(max(0, centre - 20), min(100, centre + 20), 10, 10)

    grey = chroma < 0.1
    return _colour(
        None if grey else HueRangeBounds(round(hue) - 15, round(hue) + 15, 15, 15),
        _GREY_BAND if grey else band(chroma),
        band(light),
    )


def _arc(hues: np.ndarray) -> tuple[float, float]:
    """The smallest arc `(start, end)`, forward, holding every hue."""
    h = np.unique(np.mod(hues, 360.0))
    if len(h) == 1:
        return float(h[0]), float(h[0])
    gaps = np.diff(np.append(h, h[0] + 360.0))
    widest = int(np.argmax(gaps))
    return float(h[(widest + 1) % len(h)]), float(h[widest])


def _round_out(low, high, others):
    """`low` and `high` rounded outward to whole numbers, each kept as it
    was where rounding would take in a value from `others`."""
    down, up = math.floor(low), math.ceil(high)
    if np.any((others >= down) & (others < low)):
        down = low
    if np.any((others > high) & (others <= up)):
        up = high
    return down, up


def _round_arc_out(start, end, others):
    down, up = math.floor(start), math.ceil(end)
    before, past = np.mod(start - others, 360.0), np.mod(others - end, 360.0)
    if np.any((before > 0) & (before <= start - down)):
        down = start
    if np.any((past > 0) & (past <= up - end)):
        up = end
    return down % 360.0, up % 360.0


def _floored(falloff: float, nominal: float) -> float:
    """A cut falloff, rounded down to a tenth and kept to the floor."""
    if falloff >= nominal:
        return nominal
    return max(FALLOFF_FLOOR, math.floor(falloff * 10.0) / 10.0)


def _node_of(node) -> tuple[int, int | None]:
    if isinstance(node, Node):
        return FAMILIES.index(node.family), None if node.tier is None else TIERS.index(node.tier)
    family, tier = _codes(*_figures(node[:3]))
    return int(family[0]), int(tier[0])


def fitted(node: Node | Sequence[int], samples: Samples) -> Fit | None:
    """A Colour range region holding `node`'s colours among `samples`, with
    its falloffs kept off every other colour there (module docstring). A
    colour (RGB) fits the tier `classify` gives it, which need not be among
    the samples. None when the node holds fewer than two distinct colours,
    since one colour has no extent to fit: `picked_band` is the fallback."""
    used = samples.weights > 0
    rgb, weights = samples.rgb[used], samples.weights[used]
    family_code, tier_code = _node_of(node)
    family, tier = _codes(*_figures(rgb))
    members = family == family_code
    if tier_code is not None:
        members &= tier == tier_code
    if len(np.unique(rgb[members], axis=0)) < 2:
        return None
    hue, chroma, light = _figures(rgb)
    grey = FAMILIES[family_code] == GREYS
    nominal_hue = 0.0
    if not grey:
        nominal = WORDS[FAMILIES[family_code]].criterion.hue
        nominal_hue = float(nominal.falloff_left)

    # The cores: the members' extent, widened by half a bin when pooled.
    c_low, c_high = float(chroma[members].min()), float(chroma[members].max())
    l_low, l_high = float(light[members].min()), float(light[members].max())
    start = end = 0.0
    if not grey:
        start, end = _arc(hue[members])
    if samples.pooled:
        half = POOL_STEP / 2 / 255 * 100
        c_low, c_high, l_low, l_high = c_low - half, c_high + half, l_low - half, l_high + half
        if not grey:
            # A channel moved half a bin turns a colour's hue by 60 * half / chroma degrees.
            turn = np.minimum(nominal_hue, 60.0 * half / np.maximum(chroma[members], GREY_CHROMA))
            offset = np.mod(hue[members] - start, 360.0)
            start, end = start + float((offset - turn).min()), start + float((offset + turn).max())
    others = ~members
    c_low, c_high = max(c_low, 0.0), min(c_high, 100.0)
    l_low, l_high = max(l_low, 0.0), min(l_high, 100.0)
    # Rounding a core out to whole numbers may not take in a colour that only
    # this figure keeps out.
    in_c = others & (chroma >= c_low) & (chroma <= c_high)
    in_l = others & (light >= l_low) & (light <= l_high)
    in_h = others
    if not grey:
        start, end = start % 360.0, end % 360.0
        in_h = others & (np.mod(hue - start, 360.0) <= np.mod(end - start, 360.0))
        start, end = _round_arc_out(start, end, hue[in_c & in_l])
    c_low, c_high = _round_out(c_low, c_high, chroma[in_l & in_h])
    l_low, l_high = _round_out(l_low, l_high, light[in_c & in_h])

    # Each other colour cuts the falloff of the figure it sits furthest outside in.
    oc, ol = chroma[others], light[others]
    below_c, above_c = np.maximum(c_low - oc, 0), np.maximum(oc - c_high, 0)
    below_l, above_l = np.maximum(l_low - ol, 0), np.maximum(ol - l_high, 0)
    units = [np.maximum(below_c, above_c) / BAND_FALLOFF,
             np.maximum(below_l, above_l) / BAND_FALLOFF]
    if grey:
        units.append(np.full(len(oc), -1.0))
    else:
        oh = hue[others]
        before, past = np.mod(start - oh, 360.0), np.mod(oh - end, 360.0)
        inside = np.mod(oh - start, 360.0) <= np.mod(end - start, 360.0)
        units.append(np.where(inside, 0.0, np.minimum(before, past)) / nominal_hue)
    units = np.stack(units)
    worst = units.max(axis=0)
    cutting = (worst > 0) & (worst < 1)
    figure = np.argmax(units, axis=0)

    def cut(which, distances):
        chosen = cutting & (figure == which) & (distances > 0)
        return float(distances[chosen].min()) / 2 if np.any(chosen) else math.inf

    falloffs = [min(BAND_FALLOFF, cut(0, below_c)), min(BAND_FALLOFF, cut(0, above_c)),
                min(BAND_FALLOFF, cut(1, below_l)), min(BAND_FALLOFF, cut(1, above_l))]
    falloffs = [_floored(f, BAND_FALLOFF) for f in falloffs]
    bounds = None
    if not grey:
        left = _floored(min(nominal_hue, cut(2, before)), nominal_hue)
        right = _floored(min(nominal_hue, cut(2, past)), nominal_hue)
        bounds = HueRangeBounds(start, end, left, right)
    region = _colour(
        bounds,
        BandBounds(c_low, c_high, falloffs[0], falloffs[1]),
        BandBounds(l_low, l_high, falloffs[2], falloffs[3]),
    )
    return Fit(region, _also_reached(region, rgb, weights, others, family, tier))


def reach(region: Region, rgb) -> np.ndarray:
    """How strongly `region` (a Colour range) reaches each colour of `rgb`."""
    hue, chroma, light = measure_colours(np.asarray(rgb, dtype=np.uint8).reshape(-1, 3))
    return range_weights(hue, chroma, light, region.hue, region.saturation, region.lightness)


def _also_reached(region, rgb, weights, others, family, tier):
    reached = others & (reach(region, rgb) > REACH_NOTED)
    groups: dict[tuple[str, str], float] = {}
    for f, t, w in zip(family[reached], tier[reached], weights[reached], strict=True):
        key = (FAMILIES[f], TIERS[t])
        groups[key] = groups.get(key, 0.0) + float(w)
    return tuple(sorted(groups, key=lambda k: -groups[k]))


def _ramp_codes(family: np.ndarray, hue: np.ndarray) -> np.ndarray:
    """`family` with the splits `classify` makes by lightness alone undone:
    browns join oranges, and pinks the magentas or reds of their hue. A ramp
    runs through lightness, so those splits would cut one ramp in two."""
    code = FAMILIES.index
    joined = np.where(family == code("browns"), code("oranges"), family)
    pinks = family == code("pinks")
    return np.where(pinks, np.where(np.mod(hue, 360.0) < 330, code("magentas"), code("reds")),
                    joined)


def ramps(palette, counts) -> tuple[tuple[int, int, str], ...]:
    """Runs of palette indices `(first, last, families)`, the way Doom-style
    palettes lay out their colours: consecutive opaque entries of one family
    (tier ignored) whose lightness never turns round, equal neighbours
    continuing a run. Families split by lightness alone count as one, so a
    run can be "oranges and browns" (`_ramp_codes`); `families` names every
    family in it, in `FAMILIES` order. A transparent or partly transparent
    entry, or one of another family, ends a run; an unused entry that fits
    stays in it. Runs are taken greedily from index 0, and kept when at
    least 4 long with at least 2 entries in use."""
    entries = np.asarray(palette.entries)
    n = len(entries)
    used = np.zeros(n, dtype=bool)
    counts = np.asarray(counts)[:n]
    used[:len(counts)] = counts > 0
    opaque = entries[:, 3] == 255
    hue, _chroma, light = _figures(entries[:, :3])
    family, _tier = _codes(hue, _chroma, light)
    joined = _ramp_codes(family, hue)
    runs = []
    first = 0
    while first < n:
        if not opaque[first]:
            first += 1
            continue
        last, direction = first, 0
        while last + 1 < n and opaque[last + 1] and joined[last + 1] == joined[first]:
            step = np.sign(light[last + 1] - light[last])
            if step and direction and step != direction:
                break
            direction = direction or step
            last += 1
        if last - first + 1 >= 4 and np.count_nonzero(used[first:last + 1]) >= 2:
            names = [FAMILIES[f] for f in sorted(set(family[first:last + 1].tolist()))]
            runs.append((first, last, " and ".join(names)))
        first = last + 1
    return tuple(runs)


__all__ = [
    "FAMILIES", "TIERS", "WORDS", "Fit", "Node", "Word", "census", "classify", "fitted",
    "label", "name_of", "picked_band", "ramps", "reach",
]
