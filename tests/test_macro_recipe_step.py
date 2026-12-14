"""A macro step that runs a recolour recipe: its file shape, its replay and
what describes it.

The replay tests compare against oracles that do not go through
`run_recipe`: `commit_recipe` for a region recipe and a plain macro replay of
the chain for a plain one. The window's recipe rows and the macro step both
call `run_recipe`, so comparing those two could not fail.
"""

from __future__ import annotations

import colorsys
import json

import numpy as np
import pytest

from daubed.core.document import Document
from daubed.core.geometry import Rect, Size
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.core.palette_ops import HueRangeBounds
from daubed.core.recolour_regions import (
    KIND_COLOUR,
    KIND_INDICES,
    KIND_REST,
    KIND_WHOLE,
    Quick,
    Recipe,
    RecipeError,
    Region,
)
from daubed.core.selection import Selection
from daubed.ops import OPERATIONS
from daubed.ops.macro import (
    NO_ADJUSTMENTS,
    Macro,
    MacroError,
    MacroRecipeStep,
    MacroStep,
    check,
    describe_step,
    describe_step_changes,
    is_long_running,
    prepare,
    replay,
    short_description,
)
from daubed.ops.palette_space import SELECTION_ON_INDEXED_REASON
from daubed.ops.recolour_chain import (
    NEEDS_INDEXED,
    as_macro,
    commit_recipe,
    plain_chain,
    recipe_from_json,
    step_refusal,
)

REDS = HueRangeBounds(345, 15, 30, 30)


def _sweep_rgba(shift: int = 0) -> Document:
    """36 hues ten degrees apart over three rows, opaque. `shift` turns
    every hue, so two documents give a region different pixels to reach."""
    pixels = np.zeros((3, 36, 4), dtype=np.uint8)
    for y, (lightness, saturation) in enumerate(((0.5, 1.0), (0.75, 0.6), (0.25, 0.8))):
        for x in range(36):
            rgb = colorsys.hls_to_rgb(((x + shift) % 36) / 36.0, lightness, saturation)
            pixels[y, x] = [round(channel * 255) for channel in rgb] + [255]
    return Document(
        size=Size(36, 3), kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels, name="L0")]
    )


def _indexed_transparent_at_5() -> Document:
    entries = np.array(
        [
            [10, 20, 30, 255],
            [200, 40, 40, 255],
            [90, 60, 30, 255],
            [40, 200, 40, 255],
            [120, 120, 200, 255],
            [0, 0, 0, 0],
            [250, 250, 250, 255],
        ],
        dtype=np.uint8,
    )
    pixels = np.random.default_rng(7).integers(0, len(entries), size=(4, 6), dtype=np.uint8)
    return Document(
        size=Size(6, 4),
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=pixels, name="L0")],
        palette=Palette(entries=entries, trns_length=6),
    )


def _regions_recipe() -> Recipe:
    return Recipe(
        "warm",
        "Warm",
        (
            Region(KIND_COLOUR, name="Reds", hue=REDS, quick=Quick(hue=120)),
            Region(KIND_REST, steps=(MacroStep("levels", {"rgb_in_black": 40}),)),
        ),
    )


def _indices_recipe() -> Recipe:
    return Recipe(
        "pal",
        "Pal",
        (Region(KIND_INDICES, first_index=1, last_index=2, steps=(MacroStep("invert"),)),),
    )


def _plain_recipe() -> Recipe:
    return Recipe(
        "plain",
        "Plain",
        (
            Region(KIND_WHOLE, steps=(MacroStep("invert"), MacroStep("posterize"))),
            Region(KIND_COLOUR, enabled=False, hue=REDS),
        ),
    )


def _macro(*steps) -> Macro:
    return Macro("m", "M", steps)


def _layer_and_palette(document):
    palette = None if document.palette is None else np.asarray(document.palette.entries)
    return document.active_layer.pixels, palette


def _same(one, other) -> bool:
    (pixels, palette), (pixels2, palette2) = _layer_and_palette(one), _layer_and_palette(other)
    if not np.array_equal(pixels, pixels2):
        return False
    return (palette is None and palette2 is None) or np.array_equal(palette, palette2)


# The file shape.


def test_a_recipe_step_writes_version_four_and_reads_back_equal():
    macro = _macro(MacroStep("invert"), MacroRecipeStep(_regions_recipe(), "warm"))
    data = json.loads(json.dumps(macro.to_json_ready()))
    assert data["version"] == 4
    assert data["steps"][1]["source"] == "warm"
    assert data["steps"][1]["recipe"]["format"] == "daubed-recolour-recipe"
    assert Macro.from_json_ready(data, "m") == macro


def test_an_unsaved_recipe_step_round_trips_equal_whatever_its_recipe_was_named():
    recipe = Recipe("recolour-wizard", "Recolour Wizard", _regions_recipe().regions)
    macro = _macro(MacroRecipeStep(recipe))
    data = json.loads(json.dumps(macro.to_json_ready()))
    assert "source" not in data["steps"][0]
    assert Macro.from_json_ready(data, "m") == macro


def _with_step(step: dict, version: int = 4) -> dict:
    return {"format": "daubED macro", "version": version, "title": "M", "steps": [step]}


def _recipe_json() -> dict:
    return _regions_recipe().to_json_ready()


@pytest.mark.parametrize(
    "data, needle",
    [
        (_with_step({"recipe": _recipe_json()}, version=3), "step 1: recipe steps need version 4"),
        (_with_step({"recipe": _recipe_json(), "source": "../x"}), "step 1:"),
        (_with_step({"recipe": _recipe_json(), "source": None}), "step 1:"),
        (_with_step({"recipe": {**_recipe_json(), "regions": "no"}}), "step 1:"),
        (_with_step({"recipe": _recipe_json(), "operation": "invert"}), "exactly one of"),
        (
            _with_step({"recipe": {**_recipe_json(), "version": 2}}),
            "step 1: its recolour recipe is version 2, which this build does not read",
        ),
        (
            _with_step(
                {
                    "recipe": {
                        **_recipe_json(),
                        "regions": [
                            {"kind": "whole_image", "steps": [{"recipe": _recipe_json()}]}
                        ],
                    }
                }
            ),
            "step 1: region 1: step 1 is a recolour recipe",
        ),
    ],
)
def test_a_malformed_recipe_step_refuses_the_whole_file_naming_the_step(data, needle):
    with pytest.raises(MacroError) as error:
        Macro.from_json_ready(data, "m")
    assert needle in str(error.value)


def test_a_recipe_file_refuses_a_nested_recipe_step_too():
    data = {**_recipe_json(), "regions": [{"kind": "whole_image", "steps": [{"recipe": {}}]}]}
    with pytest.raises(RecipeError, match="region 1: step 1 is a recolour recipe"):
        recipe_from_json(data, "x")


# Replay.


@pytest.mark.parametrize("make", [_sweep_rgba, _indexed_transparent_at_5])
def test_a_region_recipe_step_replays_as_commit_recipe(make):
    document, oracle = make(), make()
    outcome = replay(_macro(MacroRecipeStep(_regions_recipe(), "warm")), document)
    expected = commit_recipe(oracle, _regions_recipe())
    assert outcome.completed and expected.completed
    assert outcome.applied == 1
    assert _same(document, oracle)
    assert not _same(document, make())
    assert len(document.history.undo_items()) == 1


@pytest.mark.parametrize("make", [_sweep_rgba, _indexed_transparent_at_5])
def test_a_plain_chain_recipe_step_replays_as_its_chain(make):
    document, oracle = make(), make()
    outcome = replay(_macro(MacroRecipeStep(_plain_recipe())), document)
    replay(as_macro(plain_chain(_plain_recipe())), oracle)
    assert outcome.completed and outcome.applied == 1
    assert _same(document, oracle)
    assert not _same(document, make())


def test_an_indices_recipe_step_writes_the_expected_entries():
    document = _indexed_transparent_at_5()
    before = np.asarray(document.palette.entries).copy()
    outcome = replay(_macro(MacroRecipeStep(_indices_recipe(), "pal")), document)
    assert outcome.completed
    entries = np.asarray(document.palette.entries)
    assert entries[1].tolist() == [55, 215, 215, 255]
    assert entries[2].tolist() == [165, 195, 225, 255]
    keep = [0, 3, 4, 5, 6]
    assert np.array_equal(entries[keep], before[keep])


def test_one_macro_run_on_two_images_measures_each():
    macro = _macro(MacroRecipeStep(_regions_recipe(), "warm"))
    for shift in (0, 9):
        document, oracle = _sweep_rgba(shift), _sweep_rgba(shift)
        replay(macro, document)
        commit_recipe(oracle, _regions_recipe())
        assert _same(document, oracle)


def test_a_recipe_step_that_refuses_rolls_back_the_whole_macro():
    document = _sweep_rgba()
    pixels = document.active_layer.pixels.copy()
    outcome = replay(
        _macro(MacroStep("invert"), MacroRecipeStep(_indices_recipe(), "pal")), document
    )
    assert not outcome.completed and outcome.refused_at == 1
    assert 'Step 2 (Recolour Recipe "Pal")' in outcome.reason
    assert NEEDS_INDEXED in outcome.reason
    assert np.array_equal(document.active_layer.pixels, pixels)
    assert document.history.undo_items() == ()


def _bad_value_recipe() -> Recipe:
    return Recipe(
        "bad",
        "Bad",
        (
            Region(KIND_WHOLE, steps=(MacroStep("invert"),)),
            Region(KIND_REST, steps=(MacroStep("posterize", {"red": "lots"}),)),
        ),
    )


def test_a_bad_value_inside_a_recipe_refuses_before_any_step_runs():
    macro = _macro(MacroStep("invert"), MacroRecipeStep(_bad_value_recipe()))
    prepared, index, reason = prepare(macro, OPERATIONS)
    assert prepared is None and index == 1
    assert "Region 2 (Everything else)" in reason
    document = _sweep_rgba()
    assert "Region 2" in check(macro, document)
    outcome = replay(macro, document)
    assert outcome.refused_at == 1 and document.history.undo_items() == ()


def test_an_empty_plain_chain_refuses_up_front():
    recipe = Recipe("e", "E", (Region(KIND_WHOLE),))
    prepared, index, reason = prepare(_macro(MacroRecipeStep(recipe)), OPERATIONS)
    assert prepared is None and NO_ADJUSTMENTS in reason


def test_check_greys_what_a_region_refuses_on_the_probe_and_passes_the_rest():
    assert NEEDS_INDEXED in check(_macro(MacroRecipeStep(_indices_recipe())), _sweep_rgba())
    indexed = _indexed_transparent_at_5()
    indexed.selection = Selection.from_rect(Rect(0, 0, 2, 2))
    assert SELECTION_ON_INDEXED_REASON in check(
        _macro(MacroRecipeStep(_regions_recipe())), indexed
    )
    assert check(_macro(MacroRecipeStep(_regions_recipe())), _sweep_rgba()) == ""
    assert check(_macro(MacroRecipeStep(_indices_recipe())), _indexed_transparent_at_5()) == ""


# Describing it.


def test_a_recipe_step_describes_its_regions_and_is_never_long_running():
    step = MacroRecipeStep(_regions_recipe(), "warm")
    assert short_description(step) == 'Recolour Recipe "Warm": 2 regions'
    heading, rows, at_default = describe_step_changes(step)
    assert heading == 'Recolour Recipe "Warm"' and at_default == 0
    assert [label for label, _text in rows] == ["Region 1 (Reds)", "Region 2 (Everything else)"]
    assert "Hue / Saturation" in rows[0][1] and "Levels" in rows[1][1]
    assert describe_step(step).startswith('Recolour Recipe "Warm": Region 1 (Reds): ')
    assert not is_long_running(step)


def test_the_wizard_names_a_recipe_step_it_cannot_load():
    reason = step_refusal(MacroRecipeStep(_regions_recipe()))
    assert reason == "a recolour recipe step, which the wizard cannot load as one step"


def test_check_greys_a_plain_chain_step_the_probe_refuses():
    indexed = _indexed_transparent_at_5()
    indexed.selection = Selection.from_rect(Rect(0, 0, 2, 2))
    reason = check(_macro(MacroRecipeStep(_plain_recipe())), indexed)
    assert 'Step 1 (Recolour Recipe "Plain"): Step 1 (Invert' in reason


def test_a_plain_chain_step_refusing_midway_rolls_back_the_whole_macro():
    recipe = Recipe(
        "p", "P", (Region(KIND_WHOLE, steps=(MacroStep("invert"), MacroStep("apply_colormap"))),)
    )
    document = _sweep_rgba()
    pixels = document.active_layer.pixels.copy()
    outcome = replay(_macro(MacroStep("invert"), MacroRecipeStep(recipe)), document)
    assert not outcome.completed and outcome.refused_at == 1
    assert 'Step 2 (Recolour Recipe "P"): Step 2 (' in outcome.reason
    assert np.array_equal(document.active_layer.pixels, pixels)
    assert document.history.undo_items() == () and document.history.redo_items() == ()
