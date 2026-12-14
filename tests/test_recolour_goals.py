"""Recolour goals: the route table (`core/recolour_goals.py`) and the solve
through the region's run (`ops/aim.py`'s `goal_aim`), landed through a real
`RegionRunner`.

The run fixtures hold dark reds in the falloff, at reach near 0.5: a colour
blended half way from red toward blue darkens on the way, so a "kept" figure
left unaimed drifts there and nowhere on a hard edge."""

from __future__ import annotations

import colorsys
from dataclasses import replace

import numpy as np
import pytest

from daubed.core import recolour_goals as rg
from daubed.core import target_solve as ts
from daubed.core.colour_words import FAMILIES, GREYS, classify
from daubed.core.document import Document
from daubed.core.geometry import Size
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.core.palette_ops import BandBounds, HueRangeBounds
from daubed.core.recolour_regions import KIND_COLOUR, Quick, Recipe, Region
from daubed.ops import aim
from tests import recolour_run_fixtures as rf

# Route table, on fixture figures.

RED = ts.Stats(ts.MEAN, 2.0, 40.0, 30.0)
GREY_STATS = ts.Stats(ts.MEAN, None, 0.0, 40.0)
BLUE = rg.GoalTarget.word("blues")


def _route(verb, stats=RED, base=Quick(), **goal):
    return rg.route(rg.Goal(verb, **goal), stats, base)


def test_keep_defaults_follow_how_exact_the_target_is():
    assert rg.keep_defaults(BLUE) == (True, True)
    assert rg.keep_defaults(rg.GoalTarget.word("blues", "light")) == (False, True)
    assert rg.keep_defaults(rg.GoalTarget.colour((40, 60, 200))) == (False, False)
    assert rg.keep_defaults(rg.GoalTarget.word(GREYS, "black")) == (False, False)
    # Plain is the family word itself.
    assert rg.GoalTarget.word("blues", "plain").kind == rg.WORD


def test_every_offered_target_word_is_the_colour_it_names():
    for family in FAMILIES:
        for tier in rg.tiers_of(family):
            target = rg.GoalTarget.word(family, tier)
            figures = ts.measure(np.array([target.colour_rgb], np.uint8))
            assert classify(*(float(v[0]) for v in figures)) == (family, tier), target


def test_a_target_is_a_word_or_a_colour():
    with pytest.raises(ValueError):
        rg.GoalTarget.word("browns", "light")
    with pytest.raises(ValueError):
        rg.GoalTarget(family="blues", rgb=(1, 2, 3))
    with pytest.raises(ValueError):
        rg.Goal(rg.CHANGE_COLOUR)


def test_change_colour_aims_hue_and_the_kept_figures_where_they_stood():
    kept = _route(rg.CHANGE_COLOUR, target=BLUE)
    assert kept.target == ts.Target(hue=240.0, saturation=40.0, lightness=30.0)
    assert kept.quick_knobs == ("hue", "saturation", "lightness") and kept.step is None
    loose = _route(rg.CHANGE_COLOUR, target=BLUE, keep_light=False, keep_vividness=False)
    figures = BLUE.figures
    assert loose.target == ts.Target(hue=240.0, saturation=float(figures["saturation"]),
                                     lightness=float(figures["lightness"]))


def test_a_grey_target_aims_saturation_and_lightness_whatever_the_region():
    black = rg.GoalTarget.word(GREYS, "black")
    for stats in (RED, GREY_STATS):
        r = _route(rg.CHANGE_COLOUR, stats=stats, target=black)
        assert r.target.hue is None and r.step is None
        assert (r.target.saturation, r.target.lightness) == (0.0, 8.0)


def test_a_picked_grey_is_a_grey_target():
    picked = rg.GoalTarget.colour((120, 122, 121))
    assert picked.is_grey
    r = _route(rg.CHANGE_COLOUR, stats=GREY_STATS, target=picked)
    assert r.step is None and r.target.hue is None


def test_a_greys_region_with_a_measurable_hue_is_still_grey():
    greyish = ts.Stats(ts.MEAN, 15.0, 5.0, 40.0)
    r = _route(rg.CHANGE_COLOUR, stats=greyish, target=BLUE)
    assert r.step[0] == "colorize" and r.step[1]["hue"] == 240
    assert r.step_knob == "saturation" and r.target.hue is None
    assert r.target.saturation == rg.GREY_KEPT_CHROMA and r.target.lightness == 40.0
    loose = _route(rg.CHANGE_COLOUR, stats=greyish, target=BLUE, keep_vividness=False)
    assert loose.target.saturation == float(BLUE.figures["saturation"])


@pytest.mark.parametrize("verb, figure, wanted", [
    (rg.DARKER, "lightness", 14.0), (rg.LIGHTER, "lightness", 46.0),
    (rg.MORE_VIVID, "saturation", 56.0), (rg.MUTED, "saturation", 24.0),
    (rg.GREY, "saturation", 0.0),
])
def test_relative_verbs_aim_from_the_pre_goal_figure(verb, figure, wanted):
    r = _route(verb)
    assert getattr(r.target, figure) == wanted and r.quick_knobs == (figure,)


def test_midtones_aims_the_midtones_knob_of_a_hue_saturation_step():
    r = _route(rg.MIDTONES_DARKER, strength=rg.SLIGHTLY)
    assert r.target.lightness == 22.0 and r.step == ("hue_saturation", {"midtones": 0})
    assert r.lightness_knob == "midtones" and r.quick_knobs == ()


@pytest.mark.parametrize("verb, hue, wanted", [
    (rg.WARMER, 210.0, 230.0),  # exactly opposite: up, through magenta, not green
    (rg.COOLER, 30.0, 10.0),  # exactly opposite: down, through red
    (rg.WARMER, 60.0, 40.0),  # the shorter way
    (rg.COOLER, 250.0, 230.0),
    (rg.WARMER, 25.0, 30.0),  # never past the pole
])
def test_warmer_and_cooler_turn_toward_their_pole(verb, hue, wanted):
    r = _route(verb, stats=replace(RED, hue=hue))
    assert r.target.hue == pytest.approx(wanted) and r.quick_knobs == ("hue",)


def test_warmer_at_the_pole_or_without_a_hue_does_nothing():
    assert _route(rg.WARMER, stats=replace(RED, hue=30.0)).target.is_empty
    no_hue = _route(rg.COOLER, stats=GREY_STATS)
    assert no_hue.target.is_empty and ts.NO_HUE_NOTE in no_hue.notes


@pytest.mark.parametrize("verb, colour", [
    (rg.SHADE, (0, 0, 0, 255)), (rg.TINT, (255, 255, 255, 255)), (rg.TONE, (128, 128, 128, 255)),
])
def test_shade_tint_and_tone_are_a_tint_step(verb, colour):
    r = _route(verb, strength=rg.STRONGLY)
    assert r.step == ("tint", {"colour": colour, "amount": 50}) and r.target.is_empty


def test_unset_ticks_take_the_targets_defaults():
    picked = rg.Goal(rg.CHANGE_COLOUR, rg.GoalTarget.colour((40, 60, 200)))
    assert (picked.keep_light, picked.keep_vividness) == (False, False)
    worded = rg.Goal(rg.CHANGE_COLOUR, BLUE, keep_vividness=False)
    assert (worded.keep_light, worded.keep_vividness) == (True, False)


def test_a_goal_already_met_says_so():
    white = ts.Stats(ts.MEAN, None, 0.0, 100.0)
    lighter = _route(rg.LIGHTER, stats=white)
    assert lighter.target.lightness == 100.0
    assert lighter.notes == (rg.ALREADY.format("light"),)
    assert _route(rg.DARKER).notes == ()


def test_contrast_stays_inside_quick_and_says_when_it_cannot_move():
    top = _route(rg.MORE_CONTRAST, base=Quick(contrast=400))
    assert top.quick == {"contrast": 400} and top.notes == (rg.CONTRAST_LIMIT,)
    low = _route(rg.LESS_CONTRAST, base=Quick(contrast=-80), strength=rg.STRONGLY)
    assert low.quick == {"contrast": -100} and low.notes == ()


def test_contrast_adds_to_the_pre_goal_value():
    assert _route(rg.MORE_CONTRAST, base=Quick(contrast=5)).quick == {"contrast": 30}
    assert _route(rg.LESS_CONTRAST, strength=rg.SLIGHTLY).quick == {"contrast": -10}


# Through a real run.


def _hls(hue, lightness, saturation=0.7):
    return [round(v * 255) for v in colorsys.hls_to_rgb(hue / 360.0, lightness, saturation)]


#: Dark reds: two cores, two half-reached (hue 17 and 343 under a falloff of
#: 15), then two greys the region must leave.
DARK_REDS = [_hls(0, 0.25), _hls(5, 0.3, 0.6), _hls(17, 0.22), _hls(343, 0.28, 0.65),
             [60, 60, 60], [150, 150, 150]]
SHARES = [6, 4, 9, 8, 5, 7]
REDS = Region(KIND_COLOUR, hue=HueRangeBounds(350, 10, 15, 15),
              saturation=BandBounds(15, 100, 0, 0))
GREY_BAND = Region(KIND_COLOUR, saturation=BandBounds(0, 10, 0, 0))


def _truecolour(colours, shares) -> Document:
    flat = [c for c, share in zip(colours, shares, strict=True) for _ in range(share)]
    pixels = np.zeros((1, len(flat), 4), dtype=np.uint8)
    pixels[0, :, :3] = flat
    pixels[0, :, 3] = 255
    return Document(Size(len(flat), 1), PixelKind.RGBA8, layers=[Layer(pixels=pixels, name="L0")])


def _indexed(colours, shares) -> Document:
    """The transparent entry at index 5, so misaligned samples would show."""
    entries = [[*rgb, 255] for rgb in colours]
    entries.insert(5, [200, 0, 0, 0])
    palette = Palette(np.array(entries, dtype=np.uint8))
    counts = [*shares[:5], 7, *shares[5:]]
    flat = [index for index, share in enumerate(counts) for _ in range(share)]
    return Document(Size(len(flat), 1), PixelKind.INDEX8, palette=palette,
                    layers=[Layer(pixels=np.array([flat], dtype=np.uint8), name="L0")])


def _build(kind, colours=DARK_REDS, shares=SHARES):
    return _truecolour(colours, shares) if kind == "truecolour" else _indexed(colours, shares)


@pytest.fixture(params=["truecolour", "indexed"])
def kind(request):
    return request.param


def _recipe(*regions) -> Recipe:
    return Recipe("r", "R", tuple(regions))


def _apply(document, recipe, row, goal, base=None):
    """`(recipe with the goal applied to row, GoalAim)`: Quick set, the
    goal's step put first among the region's own."""
    region = recipe.regions[row]
    result = aim.goal_aim(rf.quick_region(row, rf.run(document, recipe)),
                          region.quick if base is None else base, goal)
    steps = ((result.step,) if result.step else ()) + region.steps
    regions = list(recipe.regions)
    regions[row] = replace(region, quick=result.quick, steps=steps)
    return _recipe(*regions), result


def _colours_after(document, recipe):
    final = rf.run(document, recipe).final_state()
    if document.palette is not None:
        return np.asarray(final.palette.entries)[:, :3]
    return final.layer.pixels[0, :, :3]


def _matches(result, landed):
    for name in ("hue", "saturation", "lightness"):
        if getattr(landed, name) is not None:
            assert getattr(result.after, name) == pytest.approx(getattr(landed, name), abs=0.01)


def test_the_fixture_reaches_colours_about_half():
    reach = rf.quick_region(0, rf.run(_build("truecolour"), _recipe(REDS))).reach
    assert np.any((reach > 0.3) & (reach < 0.7))


def test_dark_reds_change_colour_to_blue_keeping_light_dark_and_vividness(kind):
    document = _build(kind)
    recipe = _recipe(REDS)
    before = rf.landed(document, recipe, 0)
    goal = rg.Goal(rg.CHANGE_COLOUR, BLUE, keep_light=True, keep_vividness=True)
    applied, result = _apply(document, recipe, 0, goal)
    landed = rf.landed(document, applied, 0)
    assert abs(ts._wrap(landed.hue - 240.0)) <= ts.HUE_OFF_TARGET
    assert abs(landed.lightness - before.lightness) <= ts.OFF_TARGET
    assert abs(landed.saturation - before.saturation) <= ts.OFF_TARGET
    assert result.step is None
    _matches(result, landed)
    # The greys are not the region's.
    greys = np.array(DARK_REDS[4:])
    after = _colours_after(document, applied)
    for grey in greys:
        assert np.any(np.all(after == grey, axis=-1)), grey


def test_without_keep_light_and_dark_the_lightness_lands_on_the_targets(kind):
    document = _build(kind)
    goal = rg.Goal(rg.CHANGE_COLOUR, BLUE, keep_light=False, keep_vividness=True)
    applied, _result = _apply(document, _recipe(REDS), 0, goal)
    landed = rf.landed(document, applied, 0)
    assert abs(landed.lightness - BLUE.figures["lightness"]) <= ts.OFF_TARGET
    assert abs(ts._wrap(landed.hue - 240.0)) <= ts.HUE_OFF_TARGET
    before = rf.landed(document, _recipe(REDS), 0)
    assert abs(landed.saturation - before.saturation) <= ts.OFF_TARGET


#: Greys round lightness 20 and round 80: at 50 chroma equals HLS saturation,
#: so a Colorize Saturation copied from the chroma wanted would pass there.
DARK_GREYS = [[40, 40, 40], [51, 51, 51], [64, 64, 64]]
LIGHT_GREYS = [[191, 191, 191], [204, 204, 204], [217, 217, 217]]


@pytest.mark.parametrize("greys", [DARK_GREYS, LIGHT_GREYS], ids=["dark", "light"])
@pytest.mark.parametrize("target, keep_vividness, chroma", [
    (BLUE, True, rg.GREY_KEPT_CHROMA),
    (rg.GoalTarget.colour((60, 60, 120)), False, 100 * 60 / 255),
], ids=["kept", "picked"])
def test_a_grey_region_is_colorized_to_the_chroma_asked_for(
    kind, greys, target, keep_vividness, chroma
):
    document = _build(kind, greys, [3, 4, 5])
    recipe = _recipe(GREY_BAND)
    before = rf.landed(document, recipe, 0)
    goal = rg.Goal(rg.CHANGE_COLOUR, target, keep_light=True, keep_vividness=keep_vividness)
    applied, result = _apply(document, recipe, 0, goal)
    assert result.step.operation == "colorize"
    assert result.step.values["hue"] == target.figures["hue"]
    landed = rf.landed(document, applied, 0)
    assert abs(landed.saturation - chroma) <= ts.OFF_TARGET
    assert abs(landed.lightness - before.lightness) <= ts.OFF_TARGET
    assert abs(ts._wrap(landed.hue - target.figures["hue"])) <= ts.HUE_OFF_TARGET
    _matches(result, landed)


def test_a_relative_goal_reapplied_from_its_base_lands_where_once_does(kind):
    document = _build(kind)
    recipe = _recipe(replace(REDS, quick=Quick(contrast=10)))
    base = recipe.regions[0].quick
    goal = rg.Goal(rg.LIGHTER)
    once, _ = _apply(document, recipe, 0, goal)
    # Changed or reapplied, the goal starts again from its pre-goal base.
    twice, _ = _apply(document, once, 0, goal, base=base)
    assert twice.regions[0].quick == once.regions[0].quick
    landed = rf.landed(document, twice, 0).lightness
    assert abs(landed - (rf.landed(document, recipe, 0).lightness + 16)) <= ts.OFF_TARGET
    # What it guards against: measured from where the first left it, it stacks.
    stacked, _ = _apply(document, once, 0, goal)
    assert rf.landed(document, stacked, 0).lightness > landed + 8


@pytest.mark.parametrize("verb, figure, delta", [
    (rg.DARKER, "lightness", -16), (rg.LIGHTER, "lightness", 16),
    (rg.MIDTONES_DARKER, "lightness", -16), (rg.MIDTONES_LIGHTER, "lightness", 16),
    (rg.MORE_VIVID, "saturation", 16), (rg.MUTED, "saturation", -16),
    (rg.WARMER, "hue", 20), (rg.COOLER, "hue", -20),
])
def test_aimed_verbs_land_through_the_run(kind, verb, figure, delta):
    document = _build(kind)
    recipe = _recipe(REDS)
    before = rf.landed(document, recipe, 0)
    applied, result = _apply(document, recipe, 0, rg.Goal(verb))
    landed = rf.landed(document, applied, 0)
    if figure == "hue":
        assert abs(ts._wrap(landed.hue - before.hue - delta)) <= ts.HUE_OFF_TARGET
    else:
        assert abs(getattr(landed, figure) - getattr(before, figure) - delta) <= ts.OFF_TARGET
    _matches(result, landed)


@pytest.mark.parametrize("goal", [
    rg.Goal(rg.SHADE), rg.Goal(rg.TINT, strength=rg.STRONGLY), rg.Goal(rg.TONE),
    rg.Goal(rg.TINT_WITH, rg.GoalTarget.colour((40, 200, 90))),
    rg.Goal(rg.MORE_CONTRAST), rg.Goal(rg.GREY),
], ids=lambda goal: goal.verb)
def test_the_after_figures_are_what_the_run_gives(kind, goal):
    document = _build(kind)
    recipe = _recipe(replace(REDS, quick=Quick(hue=10)))
    applied, result = _apply(document, recipe, 0, goal)
    assert result.before == aim.quick_now(
        rf.quick_region(0, rf.run(document, recipe)), recipe.regions[0].quick, ts.MEAN)
    _matches(result, rf.landed(document, applied, 0))


def test_an_empty_region_sets_nothing_up():
    empty = aim.QuickRegion(ts.EMPTY, np.zeros(0), False)
    base = Quick(hue=5)
    for goal in (rg.Goal(rg.CHANGE_COLOUR, BLUE), rg.Goal(rg.SHADE)):
        result = aim.goal_aim(empty, base, goal)
        assert (result.quick, result.step) == (base, None)
        assert result.notes == (aim.EMPTY_REGION,)


def test_midtones_with_nothing_to_move_adds_no_step(kind):
    document = _build(kind, [[0, 0, 0], [0, 0, 0], [0, 0, 0]], [2, 3, 4])
    recipe = _recipe(Region(KIND_COLOUR, saturation=BandBounds(0, 10, 0, 0)))
    applied, result = _apply(document, recipe, 0, rg.Goal(rg.MIDTONES_DARKER))
    assert result.step is None and applied.regions[0].steps == ()
    assert rg.ALREADY.format("dark") in result.notes


def test_colorize_through_a_soft_edged_greys_region_predicts_the_run(kind):
    greys = [[40, 40, 40], [64, 64, 64], [150, 140, 136], [120, 112, 100]]
    document = _build(kind, greys, [3, 4, 5, 6])
    soft = Region(KIND_COLOUR, saturation=BandBounds(0, 5, 0, 20))
    recipe = _recipe(soft)
    assert np.any(rf.quick_region(0, rf.run(document, recipe)).reach < 1.0)
    applied, result = _apply(document, recipe, 0, rg.Goal(rg.CHANGE_COLOUR, BLUE))
    assert result.step.operation == "colorize"
    _matches(result, rf.landed(document, applied, 0))


# Words for a goal and the region it made.

def test_describe_names_the_target_the_ticks_and_the_strength():
    assert rg.describe(rg.Goal(rg.CHANGE_COLOUR, BLUE)) == (
        "change colour to blue, keep light, dark and vividness")
    light = rg.GoalTarget.word("blues", "light")
    assert rg.describe(rg.Goal(rg.CHANGE_COLOUR, light)) == (
        "change colour to light blue, keep vividness")
    picked = rg.GoalTarget.colour((51, 102, 204))
    assert rg.describe(rg.Goal(rg.CHANGE_COLOUR, picked)) == "change colour to #3366cc"
    # A grey target has nothing to keep, whatever the ticks say.
    black = rg.GoalTarget.word(GREYS, "black")
    assert rg.describe(rg.Goal(rg.CHANGE_COLOUR, black, True, True)) == "change colour to black"
    assert rg.describe(rg.Goal(rg.DARKER, strength=rg.STRONGLY)) == "darker, strongly"
    assert rg.describe(rg.Goal(rg.GREY)) == "grey"
    assert rg.describe(rg.Goal(rg.TINT_WITH, picked)) == "tint with #3366cc, moderately"


def test_region_name_reads_from_the_figures_never_a_stacked_name():
    dark_red = ts.Stats(ts.MEAN, 2.0, 40.0, 25.0)
    dark_blue = ts.Stats(ts.MEAN, 240.0, 40.0, 25.0)
    goal = rg.Goal(rg.CHANGE_COLOUR, BLUE)
    assert rg.region_name(goal, dark_red, dark_blue) == "Dark reds to dark blue"
    grey = ts.Stats(ts.MEAN, None, 2.0, 50.0)
    assert rg.region_name(goal, grey, dark_blue) == "Greys to dark blue"
    # Same family and tier after: say what the goal did instead.
    contrast = rg.Goal(rg.MORE_CONTRAST)
    assert rg.region_name(contrast, dark_red, dark_red) == "Dark reds, more contrast"
    assert rg.region_name(goal, dark_red, dark_red) == (
        "Dark reds, change colour to blue, keep light, dark and vividness")
