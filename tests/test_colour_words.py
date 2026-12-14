"""Colour words: the word table, the hard-edged partition, the census tree,
regions fitted to an image's colours, and palette ramps."""

from __future__ import annotations

import numpy as np
import pytest

from daubed.core import colour_words as cw
from daubed.core.palette import Palette
from daubed.core.palette_ops import DEFAULT_RANGE_BOUNDS, BandBounds
from daubed.core.recolour_regions import KIND_COLOUR, Region
from daubed.core.target_solve import Samples, measure


def _rgb(hue: float, chroma: float, lightness: float) -> tuple[int, int, int]:
    """The colour with this HLS hue (degrees), chroma and lightness (percent)."""
    top, bottom = (lightness + chroma / 2) * 2.55, (lightness - chroma / 2) * 2.55
    assert 0 <= bottom <= top <= 255, "no such colour"
    sextant, within = divmod(hue % 360 / 60.0, 1.0)
    rising, falling = bottom + (top - bottom) * within, top - (top - bottom) * within
    r, g, b = (
        (top, rising, bottom), (falling, top, bottom), (bottom, top, rising),
        (bottom, falling, top), (rising, bottom, top), (top, bottom, falling),
    )[int(sextant)]
    return round(r), round(g), round(b)


def _samples(*colours, weights=None) -> Samples:
    rgb = np.array(colours, dtype=np.uint8)
    return Samples(rgb, np.ones(len(rgb)) if weights is None else np.asarray(weights, float))


def _reach(region, *colours) -> np.ndarray:
    return cw.reach(region, np.array(colours, dtype=np.uint8))


def test_the_helper_builds_the_figures_it_is_asked_for():
    for figures in ((0, 60, 50), (130, 30, 20), (330, 40, 62)):
        got = [float(v[0]) for v in measure(np.array([_rgb(*figures)], dtype=np.uint8))]
        assert got == pytest.approx(figures, abs=0.8)


# The word table


def test_the_words_and_their_kinds():
    assert [(w.name, w.kind) for w in cw.WORDS.values()] == [
        ("reds", "colour"), ("oranges", "colour"), ("browns", "colour"),
        ("yellows", "colour"), ("greens", "colour"), ("cyans", "colour"),
        ("blues", "colour"), ("purples", "colour"), ("magentas", "colour"),
        ("pinks", "colour"), ("greys", "colour"), ("blacks", "colour"),
        ("whites", "colour"), ("shadows", "modifier"), ("midtones", "modifier"),
        ("highlights", "modifier"), ("vivid", "modifier"), ("muted", "modifier"),
    ]
    assert all(w.criterion.kind == KIND_COLOUR for w in cw.WORDS.values())
    assert all((w.target is None) == (w.kind == "modifier") for w in cw.WORDS.values())


def test_the_six_primaries_are_hue_saturations_ranges():
    for name, bounds in DEFAULT_RANGE_BOUNDS.items():
        assert cw.WORDS[name].criterion == Region(KIND_COLOUR, hue=bounds)


@pytest.mark.parametrize("word", [w for w in cw.WORDS.values() if w.target])
def test_a_colour_words_target_is_named_by_that_word_and_inside_its_criterion(word):
    assert cw.name_of(word.target) == word.name.capitalize()
    assert _reach(word.criterion, word.target)[0] == 1.0


def test_black_and_white_as_targets_keep_room_for_shading():
    for name, lightness in (("blacks", 8), ("whites", 94)):
        assert round(float(measure(np.array([cw.WORDS[name].target], np.uint8))[2][0])) == lightness


# The partition


@pytest.mark.parametrize("figures,expected", [
    ((30, 5, 10), ("greys", "black")),
    ((30, 40, 40), ("browns", "plain")),
    ((30, 40, 50), ("oranges", "plain")),
    ((330, 40, 50), ("reds", "plain")),
    ((330, 40, 60), ("pinks", "plain")),
    ((320, 40, 50), ("magentas", "plain")),
    ((15, 40, 50), ("oranges", "plain")),
    ((45, 40, 50), ("yellows", "plain")),
    ((255, 40, 50), ("purples", "plain")),
    ((14.9, 40, 50), ("reds", "plain")),
    ((0, 9.9, 50), ("greys", "plain")),
    ((0, 10, 50), ("reds", "plain")),
    ((240, 40, 34.9), ("blues", "dark")),
    ((240, 40, 65), ("blues", "light")),
    ((0, 0, 14.9), ("greys", "black")),
    ((0, 0, 20), ("greys", "dark")),
    ((0, 0, 70), ("greys", "light")),
    ((0, 0, 85), ("greys", "white")),
])
def test_classify_names_colours_by_the_first_rule_that_matches(figures, expected):
    assert cw.classify(*figures) == expected


def test_labels():
    assert cw.label("reds", "dark") == "Dark reds"
    assert cw.label("reds", "dark", plural=False) == "dark red"
    assert cw.label("reds", "plain") == cw.label("reds") == "Reds"
    assert cw.label("greys", "black") == "Blacks"
    assert cw.label("greys", "white", plural=False) == "white"
    assert cw.label("greys", "light") == "Light greys"
    assert cw.name_of(_rgb(0, 50, 25)) == "Dark reds"


# The census


def test_a_census_splits_a_family_into_its_tiers_only_when_it_has_two():
    reds = [_rgb(0, 40, 25), _rgb(5, 40, 28), _rgb(0, 60, 50)]
    blues = [_rgb(240, 50, 50), _rgb(235, 40, 45)]
    census = cw.census(_samples(*reds, *blues, weights=[3, 1, 2, 1, 1]))
    assert [n.label for n in census] == ["Reds", "Blues"]
    family = census[0]
    assert family.share == pytest.approx(6 / 8)
    assert [c.label for c in family.children] == ["Dark reds", "Reds"]
    assert [c.share for c in family.children] == pytest.approx([4 / 8, 2 / 8])
    assert sum(c.share for c in family.children) == pytest.approx(family.share)
    assert census[1].children == ()
    assert census[1].colour == pytest.approx(np.mean(blues, axis=0), abs=0.5)
    assert cw.census(Samples(np.zeros((0, 3), np.uint8), np.zeros(0))) == ()


# The fit


def _fit(node, samples) -> Region:
    fit = cw.fitted(node, samples)
    assert fit is not None
    return fit.region


def test_a_fit_stops_short_of_a_group_inside_the_nominal_falloff():
    greens = [_rgb(h, 50, 50) for h in (105, 115, 125)]
    cyans = [_rgb(h, 50, 50) for h in (150, 158, 165)]
    samples = _samples(*greens, *cyans)
    nominal = cw.WORDS["greens"].criterion
    # The nominal range alone would take in part of the cyans.
    assert _reach(nominal, cyans[0])[0] > 0.1
    region = _fit(cw.census(samples)[0], samples)
    assert np.all(_reach(region, *greens) >= 0.99)
    assert np.all(_reach(region, *cyans) <= 0.01)


def test_a_fitted_dark_tier_leaves_the_plain_tier_of_the_same_hue():
    dark = [_rgb(h, 20, light) for h in (355, 0, 5) for light in (12, 20, 30)]
    plain = [_rgb(h, 20, 40) for h in (355, 0, 5)]
    samples = _samples(*dark, *plain)
    # The nominal band, 0 to 35 with falloff 10, would reach the plain reds half.
    assert _reach(Region(KIND_COLOUR, lightness=BandBounds(0, 35, 0, 10)), *plain)[0] > 0.4
    region = _fit(dark[0], samples)
    assert np.all(_reach(region, *dark) >= 0.99)
    assert np.all(_reach(region, *plain) <= 0.01)


def test_browns_and_oranges_of_one_hue_fit_apart():
    # All plain tier, so only the families' own lightness edge, 45, parts them.
    browns = [_rgb(30, 40, light) for light in (36, 40, 43)]
    oranges = [_rgb(30, 40, light) for light in (48, 55, 63)]
    samples = _samples(*browns, *oranges)
    for mine, theirs in ((browns, oranges), (oranges, browns)):
        region = _fit(mine[1], samples)
        assert np.all(_reach(region, *mine) >= 0.99)
        assert np.all(_reach(region, *theirs) <= 0.01)


def test_a_neighbour_differing_in_two_figures_is_kept_out_entirely():
    dark_reds = [_rgb(h, 40, light) for h in (350, 0, 10) for light in (20, 25, 30)]
    dark_brown = _rgb(20, 40, 34)
    samples = _samples(*dark_reds, dark_brown)
    region = _fit(dark_reds[0], samples)
    assert np.all(_reach(region, *dark_reds) >= 0.99)
    assert _reach(region, dark_brown)[0] <= 0.01


def test_one_colour_or_none_has_nothing_to_fit():
    red, blue = _rgb(0, 50, 50), _rgb(240, 50, 50)
    samples = _samples(red, red, blue, _rgb(245, 50, 50))
    assert cw.fitted(red, samples) is None
    assert cw.fitted(_rgb(120, 50, 50), samples) is None
    assert cw.fitted(blue, samples) is not None
    assert cw.fitted(blue, Samples(np.zeros((0, 3), np.uint8), np.zeros(0))) is None


def test_a_colour_inside_every_core_is_reported_not_hidden():
    magentas = [_rgb(300, 40, 70), _rgb(325, 40, 45)]
    pink = _rgb(320, 40, 60)
    samples = _samples(*magentas, pink)
    family = next(n for n in cw.census(samples) if n.family == "magentas")
    fit = cw.fitted(family, samples)
    assert cw.classify(*(float(v[0]) for v in measure(np.array([pink], np.uint8)))) == (
        "pinks", "plain")
    assert _reach(fit.region, pink)[0] == 1.0
    assert fit.also_reaches == (("pinks", "plain"),)


def test_a_neighbour_closer_than_the_floor_overlaps_and_is_reported():
    # Hue 254.65 against 255.59, either side of where blues become purples.
    blues = [_rgb(h, 50, 50) for h in (225, 240, 254.5)]
    purple = _rgb(255.5, 50, 50)
    assert cw.name_of(purple) == "Purples"
    fit = cw.fitted(blues[0], _samples(*blues, purple))
    assert fit.region.hue.falloff_right == cw.FALLOFF_FLOOR
    assert 0 < _reach(fit.region, purple)[0] < 1
    assert fit.also_reaches == (("purples", "plain"),)


def test_pooled_samples_widen_the_core_by_half_a_bin():
    members = [_rgb(0, 40, light) for light in (40, 50, 60)]
    exact = cw.fitted(members[0], _samples(*members)).region
    pooled = cw.fitted(members[0], Samples(np.array(members, np.uint8), np.ones(3), pooled=True))
    assert pooled.region.lightness.low <= exact.lightness.low - 1
    assert pooled.region.lightness.high >= exact.lightness.high + 1
    assert pooled.region.hue.core_width > exact.hue.core_width


def test_greys_fit_on_saturation_and_lightness_with_any_hue():
    greys = [(60, 60, 60), (100, 100, 100), (128, 120, 124)]
    red = _rgb(0, 40, 40)
    samples = _samples(*greys, red)
    region = _fit(next(n for n in cw.census(samples) if n.family == "greys"), samples)
    assert region.hue is None
    assert np.all(_reach(region, *greys) >= 0.99)
    assert _reach(region, red)[0] <= 0.01


# Ramps


def test_ramps_follow_one_family_while_lightness_keeps_its_direction():
    entries, used = [], []

    def add(colour, in_use=True, alpha=255):
        entries.append((*colour, alpha))
        used.append(in_use)

    for light in (80, 70, 60, 50):                    # 0..3 reds, darkening
        add(_rgb(0, 30, light))
    for light in (78, 66, 54, 42, 30):                # 4..8 reds again, from light
        add(_rgb(0, 30, light), in_use=light != 54)
    add((0, 0, 0), alpha=0)                           # 9 the transparent index
    for light, in_use in ((20, True), (30, True), (30, True), (40, False), (50, True)):
        add(_rgb(120, 30, light), in_use)             # 10..14 greens, a duplicate, one unused
    add(_rgb(240, 40, 50))                            # 15 one blue ends the greens
    for light in (20, 30, 40):                        # 16..18 too short
        add(_rgb(60, 40, light))
    for light in (90, 70, 50, 30, 10):                # 19..23 greys, whites to blacks
        add((round(light * 2.55),) * 3, in_use=light == 50)
    for light in (60, 50, 40, 30):                    # 24..27 blues, one in use
        add(_rgb(240, 40, light), in_use=light == 60)
    counts = np.where(np.array(used), 7, 0)
    palette = Palette(entries=np.array(entries, dtype=np.uint8))
    assert cw.ramps(palette, counts) == (
        (0, 3, "reds"), (4, 8, "reds"), (10, 14, "greens"),
    )
    # The greys have one entry in use; a second makes them a ramp.
    counts[19] = 1
    assert cw.ramps(palette, counts)[-1] == (19, 23, "greys")


def test_a_ramp_runs_through_a_split_classify_makes_by_lightness_alone():
    # Doom-style brown ramps darken from orange into brown, at one hue.
    entries = [(*_rgb(30, 30, light), 255) for light in (70, 60, 50, 40, 30, 20)]
    # A red ramp whose light end classify calls pink.
    entries += [(*_rgb(340, 40, light), 255) for light in (75, 65, 50, 40)]
    palette = Palette(entries=np.array(entries, dtype=np.uint8))
    assert [cw.name_of(entries[i][:3]) for i in (0, 5, 6, 9)] == [
        "Light oranges", "Dark browns", "Light pinks", "Reds"]
    assert cw.ramps(palette, np.ones(len(entries))) == (
        (0, 5, "oranges and browns"), (6, 9, "reds and pinks"),
    )
