"""Aiming the Recolour Wizard's Quick adjust (`ops/aim.py`'s `quick_*`): the
solved values, run through a real `RegionRunner`, land the region where the
run puts it, soft edge included.

Every fixture holds colours in a falloff, at reach near 0.5: on a
hard-edged region a solve that ignored the blend would land as well."""

from __future__ import annotations

import colorsys
from dataclasses import replace

import numpy as np
import pytest

from daubed.core import target_solve as ts
from daubed.core.document import Document
from daubed.core.geometry import Size
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.core.palette_ops import BandBounds, HueRangeBounds, index_counts
from daubed.core.recolour_regions import KIND_COLOUR, KIND_WHOLE, Quick, Recipe, Region
from daubed.ops import aim
from daubed.ops.recolour_chain import RegionRunner
from tests import recolour_run_fixtures as rf

#: Reds round 0 deg with a falloff of 15 either side: hue 17 or 343 is reached about half.
REDS = HueRangeBounds(350, 10, 15, 15)


def _hls(hue, lightness=0.5, saturation=0.7):
    return [round(v * 255) for v in colorsys.hls_to_rgb(hue / 360.0, lightness, saturation)]


#: Two cores, two half-reached colours (one each side), a faint one and an unreached blue.
COLOURS = [
    _hls(0, 0.45), _hls(5, 0.55), _hls(17, 0.4), _hls(343, 0.6), _hls(22, 0.5), _hls(230, 0.5),
]
#: Pixels of each, so the half-reached colours carry about half the weighted figure.
SHARES = [6, 4, 9, 8, 5, 12]


GREYS = [[60, 60, 60], [120, 120, 120], [180, 180, 180], [90, 90, 90], [128, 128, 128],
         [30, 30, 30]]


def _truecolour(colours=COLOURS) -> Document:
    flat = [colour for colour, share in zip(colours, SHARES, strict=True) for _ in range(share)]
    pixels = np.zeros((1, len(flat), 4), dtype=np.uint8)
    pixels[0, :, :3] = flat
    pixels[0, :, 3] = 255
    return Document(Size(len(flat), 1), PixelKind.RGBA8, layers=[Layer(pixels=pixels, name="L0")])


def _indexed(colours=COLOURS) -> Document:
    """The same colours as palette entries, the transparent one at index 5
    so a sample list built without it would misalign every entry after."""
    entries = [[*rgb, 255] for rgb in colours]
    entries.insert(5, [200, 0, 0, 0])
    palette = Palette(np.array(entries, dtype=np.uint8))
    shares = [*SHARES[:5], 7, *SHARES[5:]]
    flat = [index for index, share in enumerate(shares) for _ in range(share)]
    pixels = np.array([flat], dtype=np.uint8)
    return Document(Size(len(flat), 1), PixelKind.INDEX8, palette=palette,
                    layers=[Layer(pixels=pixels, name="L0")])


def _recipe(*regions) -> Recipe:
    return Recipe("r", "R", tuple(regions))


_region = rf.quick_region
_landed = rf.landed
_run = rf.run


def _aimed(document, recipe, row, target):
    """`(recipe with row's Quick aimed, Solution)`."""
    runner = RegionRunner(document)
    runner.run(recipe)
    region = recipe.regions[row]
    changed, solution = aim.quick_aim(_region(row, runner), region.quick, target)
    quick = replace(region.quick, **changed)
    regions = list(recipe.regions)
    regions[row] = replace(region, quick=quick)
    return _recipe(*regions), solution


def _miss(stats, target):
    misses = {}
    for name in ("saturation", "lightness"):
        if getattr(target, name) is not None:
            misses[name] = abs(getattr(stats, name) - getattr(target, name))
    if target.hue is not None:
        misses["hue"] = abs((stats.hue - target.hue + 180) % 360 - 180)
    return misses


def _assert_lands(stats, target):
    for name, miss in _miss(stats, target).items():
        limit = ts.HUE_OFF_TARGET if name == "hue" else ts.OFF_TARGET
        assert miss <= limit, (name, miss, stats)


@pytest.fixture(params=["truecolour", "indexed"])
def document(request):
    return _truecolour() if request.param == "truecolour" else _indexed()


def test_the_fixture_reaches_colours_about_half():
    runner = RegionRunner(_truecolour())
    runner.run(_recipe(Region(KIND_COLOUR, hue=REDS)))
    reach = _region(0, runner).reach
    assert np.any((reach > 0.3) & (reach < 0.7))


@pytest.mark.parametrize("target", [
    ts.Target(lightness=25.0),
    ts.Target(saturation=30.0, lightness=60.0),
    ts.Target(hue=40.0),
    ts.Target(hue=300.0, saturation=55.0, lightness=45.0),
])
def test_aimed_values_land_the_soft_edged_region(document, target):
    recipe = _recipe(Region(KIND_COLOUR, hue=REDS, quick=Quick(contrast=20)))
    aimed, solution = _aimed(document, recipe, 0, target)
    assert aimed.regions[0].quick.contrast == 20
    stats = _landed(document, aimed, 0)
    _assert_lands(stats, target)
    for name in _miss(stats, target):
        # What the row reports as After is what the run gives.
        assert getattr(solution.after, name) == pytest.approx(getattr(stats, name), abs=0.01)


def test_held_contrast_is_part_of_the_run_on_a_dark_region(document):
    # At lightness about 25, not 50: mid-grey is where contrast moves nothing.
    dark = [_hls(0, 0.22), _hls(5, 0.28), _hls(17, 0.2), _hls(343, 0.3), _hls(22, 0.25),
            _hls(230, 0.25)]
    doc = _truecolour(dark) if document.palette is None else _indexed(dark)
    recipe = _recipe(Region(KIND_COLOUR, hue=REDS, quick=Quick(contrast=60)))
    target = ts.Target(saturation=45.0, lightness=30.0)
    aimed, _solution = _aimed(doc, recipe, 0, target)
    _assert_lands(_landed(doc, aimed, 0), target)


def test_a_lower_region_aims_the_colours_the_upper_one_already_moved(document):
    upper = Region(KIND_COLOUR, hue=REDS, quick=Quick(hue=-40, lightness=-30))
    lower = Region(KIND_COLOUR, hue=HueRangeBounds(345, 15, 20, 20))
    target = ts.Target(lightness=55.0, saturation=40.0)
    aimed, _solution = _aimed(document, _recipe(upper, lower), 1, target)
    assert aimed.regions[0] == upper
    _assert_lands(_landed(document, aimed, 1), target)


def test_whole_image_aims_every_colour_at_full_reach(document):
    recipe = _recipe(Region(KIND_WHOLE, quick=Quick(brightness=-20)))
    target = ts.Target(lightness=60.0)
    aimed, _solution = _aimed(document, recipe, 0, target)
    _assert_lands(_landed(document, aimed, 0), target)


def test_an_unreachable_target_reports_the_closest():
    recipe = _recipe(Region(KIND_COLOUR, hue=REDS))
    aimed, solution = _aimed(_truecolour(), recipe, 0, ts.Target(lightness=100.0))
    assert aimed.regions[0].quick.lightness == 100
    assert any("closest" in note for note in solution.notes)
    assert solution.after.lightness == pytest.approx(_landed(_truecolour(), aimed, 0).lightness)


@pytest.mark.parametrize("build", [_truecolour, _indexed])
def test_a_grey_region_has_no_hue_to_aim(build):
    greys = Region(KIND_COLOUR, hue=None, saturation=BandBounds(0, 5, 0, 5))
    changed, solution = aim.quick_aim(
        _region(0, _run(build(GREYS), _recipe(greys))), Quick(), ts.Target(hue=200.0)
    )
    assert changed == {} and ts.NO_HUE_NOTE in solution.notes


def test_now_reads_the_run_under_the_current_values(document):
    recipe = _recipe(Region(KIND_COLOUR, hue=REDS, quick=Quick(hue=30, lightness=-20, contrast=15)))
    now = aim.quick_now(_region(0, _run(document, recipe)), recipe.regions[0].quick, ts.MEAN)
    landed = _landed(document, recipe, 0)
    assert (now.hue, now.saturation, now.lightness) == pytest.approx(
        (landed.hue, landed.saturation, landed.lightness), abs=0.01
    )


def test_indexed_samples_line_up_with_their_entries():
    doc = _indexed()
    runner = _run(doc, _recipe(Region(KIND_COLOUR, hue=REDS)))
    region = _region(0, runner)
    weights = runner.weights(0)
    counts = index_counts(doc)
    keep = (weights > 0) & (counts > 0) & (doc.palette.entries[:, 3] > 0)
    np.testing.assert_array_equal(region.samples.rgb, doc.palette.entries[keep, :3])
    np.testing.assert_allclose(region.reach, weights[keep])
    np.testing.assert_allclose(region.samples.weights, counts[keep] * weights[keep])


def test_gather_reached_keeps_one_colours_different_coverages():
    from daubed.core.selection import Selection

    pixels = np.zeros((1, 4, 4), dtype=np.uint8)
    pixels[0, :, :3] = [200, 40, 40]
    pixels[0, :, 3] = [255, 255, 255, 0]
    doc = Document(Size(4, 1), PixelKind.RGBA8, layers=[Layer(pixels=pixels, name="L0")])
    doc.selection = Selection.from_coverage(doc.rect, np.array([[255, 128, 128, 255]], np.uint8))
    samples, reach = ts.gather_reached(doc)
    np.testing.assert_allclose(sorted(reach), [128 / 255, 1.0])
    assert samples.weights.sum() == pytest.approx(1.0 + 2 * 128 / 255)


def test_a_soft_user_selection_and_part_transparent_pixels_are_aimed_through():
    from daubed.core.selection import Selection

    doc = _truecolour()
    count = doc.size.w
    doc.active_layer.pixels[0, ::3, 3] = 128
    doc.active_layer.pixels[0, 1::5, 3] = 40
    doc.selection = Selection.from_coverage(
        doc.rect, np.tile(np.array([255, 160, 90], np.uint8), count // 3 + 1)[None, :count]
    )
    recipe = _recipe(Region(KIND_COLOUR, hue=REDS, quick=Quick(contrast=20)))
    # Near hues only: most reach here is under a half, and a colour blended
    # less than half way to its opposite keeps its own hue.
    target = ts.Target(hue=40.0, lightness=40.0)
    aimed, solution = _aimed(doc, recipe, 0, target)
    stats = _landed(doc, aimed, 0)
    _assert_lands(stats, target)
    for name in ("hue", "lightness"):
        assert getattr(solution.after, name) == pytest.approx(getattr(stats, name), abs=0.01)


def test_above_the_exact_cap_the_pooled_samples_still_land():
    rng = np.random.default_rng(3)
    side = 400
    pixels = np.empty((side, side, 4), dtype=np.uint8)
    pixels[..., :3] = rng.integers(0, 256, size=(side, side, 3), dtype=np.uint8)
    pixels[..., 3] = 255
    doc = Document(Size(side, side), PixelKind.RGBA8, layers=[Layer(pixels=pixels, name="L0")])
    recipe = _recipe(Region(KIND_COLOUR, hue=REDS))
    runner = _run(doc, recipe)
    region = _region(0, runner)
    reached = int(np.count_nonzero(runner.weights(0)))
    # Pooled: fewer samples than the cap, standing for more reached pixels than it.
    assert len(region.reach) < ts.EXACT_COLOURS < reached
    assert np.any((region.reach > 0.3) & (region.reach < 0.9))
    target = ts.Target(hue=120.0, saturation=40.0, lightness=60.0)
    aimed, _solution = _aimed(doc, recipe, 0, target)
    _assert_lands(_landed(doc, aimed, 0), target)
