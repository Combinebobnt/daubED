"""The Recolour Wizard's model: the chain runner, its stand-ins, eligibility,
the two preview pieces it needs (`WindowPreview.palette`, `rebased`), and the
region runner and recipe commit built over the chain runner."""

from __future__ import annotations

import colorsys

import numpy as np
import pytest

from daubed.core.document import Document
from daubed.core.geometry import Rect, Size
from daubed.core.history import commands
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.core.palette_ops import HueRangeBounds, measure_colours, range_weights
from daubed.core.preview import (
    WindowPreview,
    preview_for,
    previewed_indices,
    previewed_window,
    rebased,
    state_preview,
)
from daubed.core.recolour_regions import (
    KIND_COLOUR,
    KIND_INDICES,
    KIND_REST,
    KIND_WHOLE,
    Quick,
    Recipe,
    Region,
)
from daubed.core.selection import Selection
from daubed.ops import OPERATIONS
from daubed.ops.base import CATEGORY_COLOUR, MENU_ADJUSTMENTS, MENU_EFFECTS, Operation
from daubed.ops.brightness_contrast import adjust
from daubed.ops.macro import MacroStep, replay
from daubed.ops.palette_space import SELECTION_ON_INDEXED_REASON
from daubed.ops.recolour_chain import (
    NEEDS_INDEXED,
    NO_PIXELS,
    TITLE,
    WROTE_INDICES,
    ChainRunner,
    RegionRunner,
    as_macro,
    as_recipe,
    commit_recipe,
    compile_steps,
    eligible_names,
    plain_chain,
    quick_steps,
    step_from,
    step_refusal,
)
from tests.ops_fixtures import half_feathered_selection, opaque_rgba_doc

#: Decided 2026-11-25. Hand-written on purpose: a new Colour or Tone
#: adjustment joins the wizard, and this table is where that is noticed.
WIZARD_BUILTINS = (
    "apply_colormap",
    "apply_translation",
    "black_and_white",
    "black_and_white_mix",
    "channel_mixer",
    "color_balance",
    "colorize",
    "gradient_map",
    "hue_saturation",
    "invert",
    "match_colours",
    "metallize",
    "sepia",
    "shift_to_target",
    "tint",
    "vibrance",
    "white_balance",
    "auto_contrast",
    "auto_level",
    "auto_level_midtones",
    "brightness_contrast",
    "curves",
    "exposure",
    "levels",
    "posterize",
    "shadows_highlights",
    "threshold",
)


def _indexed_doc_transparent_at_5() -> Document:
    """Transparent index 5, not 0, entries 1 and 2 duplicates, and entry 8 an
    opaque copy of the transparent entry's colour."""
    entries = np.array(
        [
            [10, 20, 30, 255],
            [90, 60, 30, 255],
            [90, 60, 30, 255],
            [200, 40, 40, 255],
            [40, 200, 40, 255],
            [0, 0, 0, 0],
            [250, 250, 250, 255],
            [120, 120, 200, 255],
            [0, 0, 0, 255],
        ],
        dtype=np.uint8,
    )
    rng = np.random.default_rng(11)
    pixels = rng.integers(0, len(entries), size=(6, 8), dtype=np.uint8)
    return Document(
        size=Size(8, 6),
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=pixels, name="L0")],
        palette=Palette(entries=entries, trns_length=6),
    )


def _two_layer_rgba() -> Document:
    document = opaque_rgba_doc(w=8, h=6)
    below = Layer(pixels=np.full((6, 8, 4), 77, dtype=np.uint8), name="below")
    document.layers.insert(0, below)
    document.active_index = 1
    return document


def _chain():
    """Levels, then Auto Level (whose transform reads the document), then
    Hue / Saturation."""
    return (
        MacroStep("levels", {"rgb_in_black": 40, "rgb_in_white": 200, "rgb_gamma": 1.6}),
        MacroStep("auto_level", {}),
        MacroStep("hue_saturation", {"hue": 40, "saturation": 25}),
    )


def _cases():
    yield "truecolour", _two_layer_rgba()
    yield "indexed-transparent-at-5", _indexed_doc_transparent_at_5()
    feathered = _two_layer_rgba()
    feathered.selection = half_feathered_selection(Rect(1, 1, 5, 4))
    yield "truecolour-feathered", feathered


@pytest.mark.parametrize("case", list(_cases()), ids=lambda case: case[0])
def test_the_stand_in_equals_the_commit_and_leaves_the_document_alone(case):
    _name, document = case
    history_before = tuple(document.history.undo_items())
    layers_before = list(document.layers)
    pixels_before = [layer.pixels.copy() for layer in document.layers]
    palette_before = document.palette

    runner = ChainRunner(document)
    results = runner.run(_chain())
    assert [result.refused for result in results] == ["", "", ""]
    final = runner.final()

    assert document.history.undo_items() == history_before
    assert all(a is b for a, b in zip(document.layers, layers_before))
    assert len(document.layers) == len(layers_before)
    for layer, before in zip(document.layers, pixels_before):
        np.testing.assert_array_equal(layer.pixels, before)
    assert document.palette is palette_before

    outcome = replay(as_macro(_chain()), document)
    assert outcome.completed
    np.testing.assert_array_equal(document.active_layer.pixels, final.active_layer.pixels)
    if document.palette is not None:
        np.testing.assert_array_equal(document.palette.entries, final.palette.entries)
        assert document.palette.trns_length == final.palette.trns_length
    assert len(document.history.undo_items()) == len(history_before) + 1


def test_a_step_keeps_the_remembered_value_the_dialog_left_out():
    """A dialog leaves a greyed field out of its values; the step must still
    carry the menu row's remembered value for it, not the default."""
    document = opaque_rgba_doc(w=8, h=6)
    remembered = {"rgb_gamma": 2.2}
    edited = {"rgb_in_black": 30}
    step = step_from("levels", remembered, edited)

    runner = ChainRunner(document)
    runner.run((step,))
    expected = opaque_rgba_doc(w=8, h=6)
    operation = OPERATIONS["levels"]()
    values = dict(operation.options, rgb_gamma=2.2, rgb_in_black=30)
    operation.apply(expected, values)
    np.testing.assert_array_equal(runner.final().active_layer.pixels, expected.active_layer.pixels)


def test_editing_a_later_step_replays_from_the_state_before_it(monkeypatch):
    document = opaque_rgba_doc(w=8, h=6)
    runner = ChainRunner(document)
    chain = list(_chain())
    runner.run(chain)
    before_third = runner.state_before(2).active_layer.pixels.copy()
    chain[2] = MacroStep("hue_saturation", {"hue": -90})
    ran = []
    real = ChainRunner._run_step
    monkeypatch.setattr(
        ChainRunner,
        "_run_step",
        lambda self, working, index: ran.append(index) or real(self, working, index),
    )
    runner.run(chain)
    assert ran == [2]
    ran.clear()
    runner.run(chain)
    assert ran == []

    fresh = ChainRunner(opaque_rgba_doc(w=8, h=6))
    fresh.run(chain)
    np.testing.assert_array_equal(runner.state_before(2).active_layer.pixels, before_third)
    np.testing.assert_array_equal(
        runner.final().active_layer.pixels, fresh.final().active_layer.pixels
    )


def test_a_dropped_checkpoint_is_rebuilt_to_the_same_state():
    document = opaque_rgba_doc(w=8, h=6)
    kept = ChainRunner(document)
    kept.run(_chain())
    capped = ChainRunner(document, byte_cap=0)
    capped.run(_chain())
    assert capped._states[1] is None and capped._states[2] is None
    assert capped.held_bytes() == 0
    for index in range(4):
        np.testing.assert_array_equal(
            capped.state_before(index).active_layer.pixels,
            kept.state_before(index).active_layer.pixels,
        )


@pytest.mark.parametrize("make", [lambda: opaque_rgba_doc(w=8, h=6), _indexed_doc_transparent_at_5])
def test_the_byte_cap_holds_during_a_run_and_a_rebuild(make, monkeypatch):
    document = make()
    layer_bytes = document.active_layer.pixels.nbytes
    runner = ChainRunner(document, byte_cap=2 * layer_bytes)
    peaks = []
    real = ChainRunner._run_step
    monkeypatch.setattr(
        ChainRunner,
        "_run_step",
        lambda self, working, index: peaks.append(self.held_bytes()) or real(self, working, index),
    )
    chain = _chain() + (MacroStep("invert", {}), MacroStep("sepia", {}))
    runner.run(chain)
    assert runner.reached == 5
    assert max(peaks) <= 2 * layer_bytes
    assert runner.held_bytes() <= 2 * layer_bytes
    assert runner._states[1] is None
    runner.state_before(1)
    assert runner.held_bytes() <= 2 * layer_bytes
    assert runner._states[1] is not None


def test_a_refusing_step_stops_the_chain_with_its_reason():
    document = opaque_rgba_doc(w=8, h=6)
    document.layers[0].locked = True
    runner = ChainRunner(document)
    results = runner.run(_chain())
    assert len(results) == 1
    assert results[0].refused
    assert runner.refusal.startswith("Step 1 (Levels): ")
    assert runner.refusal_numbered(lambda index: index + 2).startswith("Step 3 (Levels): ")
    assert runner.reached == 0
    np.testing.assert_array_equal(
        runner.final().active_layer.pixels, document.active_layer.pixels
    )


def test_eligible_operations_are_the_decided_builtins():
    assert eligible_names() == WIZARD_BUILTINS


class _AddonTint(Operation):
    name = "addon_tint"
    title = "Addon Tint..."
    menu = MENU_ADJUSTMENTS
    category = "colour"

    def apply(self, document, values):
        return False


class _ElsewhereWriter(_AddonTint):
    name = "elsewhere"

    def written_layers(self, document, values):
        return tuple(document.layers)


class _AddonEffect(_AddonTint):
    name = "addon_effect"
    menu = MENU_EFFECTS


def test_an_addon_in_colour_joins_and_one_writing_elsewhere_is_refused():
    operations = dict(OPERATIONS)
    operations.update(
        addon_tint=_AddonTint, elsewhere=_ElsewhereWriter, addon_effect=_AddonEffect
    )
    names = eligible_names(operations)
    assert "addon_tint" in names and "elsewhere" in names
    assert "addon_effect" not in names
    assert step_refusal(MacroStep("blur", {}), operations)

    runner = ChainRunner(_two_layer_rgba(), operations=operations)
    results = runner.run((MacroStep("addon_tint", {}), MacroStep("elsewhere", {})))
    assert results[0].refused == ""
    assert "other than the active" in results[1].refused


def test_window_preview_palette_shows_split_duplicates():
    document = _indexed_doc_transparent_at_5()
    runner = ChainRunner(document)
    # Two different edits reach the duplicates 1 and 2 only through a split
    # palette, which a per-entry transform of the old palette cannot express.
    entries = np.array(document.palette.entries, copy=True)
    entries[2, :3] = (1, 2, 3)
    split = Palette(entries=entries, trns_length=document.palette.trns_length)
    stand_in = runner.final()
    stand_in.palette = split
    spec = state_preview(stand_in)
    rect = document.rect
    indices, palette = previewed_indices(document, spec, rect)
    assert palette is split
    plain, plain_palette = previewed_indices(
        document, WindowPreview(layer_uid=document.active_layer.uid, render=spec.render), rect
    )
    assert plain_palette is document.palette
    np.testing.assert_array_equal(indices, plain)


@pytest.mark.parametrize("which", ["none", "hard", "feathered"])
@pytest.mark.parametrize("step", [1, 3])
def test_rebased_equals_rendering_on_the_checkpoint(which, step):
    document = _two_layer_rgba()
    if which == "hard":
        document.selection = Selection.from_rect(Rect(1, 1, 5, 3))
    elif which == "feathered":
        document.selection = half_feathered_selection(Rect(1, 1, 5, 4))
    runner = ChainRunner(document)
    runner.run(_chain()[:2])
    base = runner.final()
    spec = preview_for(OPERATIONS["hue_saturation"](), {"hue": 70, "saturation": 30}, base)
    rect = document.rect
    expected = previewed_window(base, spec, rect, step=step)
    actual = previewed_window(document, rebased(spec, base), rect, step=step)
    np.testing.assert_array_equal(actual, expected)


def test_rebased_on_indexed_carries_the_checkpoint_palette():
    document = _indexed_doc_transparent_at_5()
    runner = ChainRunner(document)
    runner.run(_chain()[:1])
    base = runner.final()
    spec = preview_for(OPERATIONS["hue_saturation"](), {"hue": 70}, base)
    expected = previewed_indices(base, spec, document.rect)
    actual = previewed_indices(document, rebased(spec, base), document.rect)
    np.testing.assert_array_equal(actual[0], expected[0])
    np.testing.assert_array_equal(actual[1].entries, expected[1].entries)


# ----------------------------------------------------------------------
# Regions
# ----------------------------------------------------------------------

REDS = HueRangeBounds(345, 15, 30, 30)
BLUES = HueRangeBounds(225, 255, 30, 30)

#: (lightness, saturation) per row of the sweep: vivid, pale, dark, grey.
_SWEEP_ROWS = ((0.5, 1.0), (0.75, 0.6), (0.25, 0.8), (0.5, 0.0))


def _sweep_pixels() -> np.ndarray:
    """36 hues, ten degrees apart, across four rows, all opaque: every hue
    range has full, partial and zero weights to land on, and a row of greys."""
    pixels = np.zeros((len(_SWEEP_ROWS), 36, 4), dtype=np.uint8)
    for y, (lightness, saturation) in enumerate(_SWEEP_ROWS):
        for x in range(36):
            rgb = colorsys.hls_to_rgb(x / 36.0, lightness, saturation)
            pixels[y, x] = [round(channel * 255) for channel in rgb] + [255]
    return pixels


def _sweep_rgba() -> Document:
    pixels = _sweep_pixels()
    return Document(
        size=Size(pixels.shape[1], pixels.shape[0]),
        kind=PixelKind.RGBA8,
        layers=[Layer(pixels=pixels, name="L0")],
    )


def _sweep_feathered() -> Document:
    document = _sweep_rgba()
    document.selection = half_feathered_selection(Rect(0, 0, 20, 3))
    return document


def _sweep_indexed() -> Document:
    """The sweep's vivid and pale rows as 72 palette entries, entry 5 (an
    orange) transparent, entry 71 a copy of entry 0's red."""
    entries = _sweep_pixels()[:2].reshape(-1, 4).copy()
    entries[5, 3] = 0
    entries[71] = entries[0]
    rng = np.random.default_rng(13)
    pixels = rng.integers(0, len(entries), size=(6, 8), dtype=np.uint8)
    return Document(
        size=Size(8, 6),
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=pixels, name="L0")],
        palette=Palette(entries=entries, trns_length=6),
    )


SWEEPS = {
    "truecolour": _sweep_rgba,
    "indexed-transparent-at-5": _sweep_indexed,
    "truecolour-feathered": _sweep_feathered,
}


def _recipe(*regions: Region) -> Recipe:
    return Recipe("test", "Test", regions)


def _reds_and_rest() -> Recipe:
    return _recipe(
        Region(KIND_COLOUR, name="Reds", hue=REDS, quick=Quick(hue=120)),
        Region(
            KIND_REST,
            steps=(MacroStep("levels", {"rgb_in_black": 40, "rgb_in_white": 200}),),
        ),
    )


def _red_coverage(pixels: np.ndarray) -> np.ndarray:
    """The reds' weight per pixel as uint8 coverage, worked out here from Hue
    / Saturation's weight function rather than asked of the runner."""
    weights = range_weights(*measure_colours(pixels[..., :3]), REDS)
    return np.rint(weights * 255.0).astype(np.uint8)


def test_a_region_blends_its_steps_by_its_weight_on_truecolour():
    document = _sweep_rgba()
    original = document.active_layer.pixels.copy()
    coverage = _red_coverage(original)
    partial = (coverage > 0) & (coverage < 255)
    assert partial.any() and (coverage == 0).any() and (coverage == 255).any()

    runner = RegionRunner(document)
    runner.run(_recipe(Region(KIND_COLOUR, hue=REDS, steps=(MacroStep("invert", {}),))))
    result = runner.final().active_layer.pixels

    rgb = original[..., :3].astype(np.float64)
    expected = np.rint(rgb + ((255.0 - rgb) - rgb) * (coverage[..., None] / 255.0))
    np.testing.assert_array_equal(result[coverage == 0], original[coverage == 0])
    full = coverage == 255
    np.testing.assert_array_equal(result[full][:, :3], 255 - original[full][:, :3])
    # The blend runs in float32, so a tie may round the other way: one level.
    assert np.abs(result[..., :3].astype(np.int16) - expected).max() <= 1
    assert np.abs(result[partial][:, :3].astype(np.int16) - original[partial][:, :3]).max() > 2
    np.testing.assert_array_equal(result[..., 3], 255)


def test_a_region_blends_its_steps_by_its_weight_per_palette_entry():
    document = _sweep_indexed()
    palette = document.palette
    indices = document.active_layer.pixels.copy()
    weights = range_weights(*measure_colours(palette.entries[:, :3]), REDS)
    weights[5] = 0.0
    half = int(np.argmin(np.abs(weights - 0.5)))
    assert 0.3 < weights[half] < 0.7 and (weights == 0).any() and (weights == 1).any()

    runner = RegionRunner(document)
    runner.run(_recipe(Region(KIND_COLOUR, hue=REDS, steps=(MacroStep("invert", {}),))))
    final = runner.final()

    rgb = palette.entries[:, :3].astype(np.float64)
    expected = np.rint(rgb + ((255.0 - rgb) - rgb) * weights[:, None])
    np.testing.assert_array_equal(final.palette.entries[:, :3], expected)
    np.testing.assert_array_equal(final.palette.entries[:, 3], palette.entries[:, 3])
    assert final.palette.trns_length == palette.trns_length == 6
    assert len(final.palette) == len(palette)
    np.testing.assert_array_equal(final.active_layer.pixels, indices)
    untouched = weights == 0
    np.testing.assert_array_equal(final.palette.entries[untouched], palette.entries[untouched])
    np.testing.assert_array_equal(final.palette.entries[71], final.palette.entries[0])
    assert not np.array_equal(final.palette.entries[half], palette.entries[half])
    assert document.palette is palette


@pytest.mark.parametrize("make", [_sweep_rgba, _sweep_indexed], ids=["truecolour", "indexed"])
def test_reach_of_a_candidate_region_is_what_its_recipe_row_would_weigh(make):
    document = make()
    blues = Region(KIND_COLOUR, hue=HueRangeBounds(200, 250, 20, 20))
    reds = Region(KIND_COLOUR, hue=REDS)
    indices = Region(KIND_INDICES, first_index=3, last_index=40)
    runner = RegionRunner(document)
    runner.run(_recipe(reds))
    held = runner.held_bytes()
    candidates = [blues, reds] + ([indices] if document.palette is not None else [])
    # Asked before any of them but reds is in a recipe, and without caching them.
    reached = [runner.reach_of(region) for region in candidates]
    assert runner.held_bytes() == held
    rest = runner.reach_of(Region(KIND_REST))

    fresh = RegionRunner(document)
    fresh.run(_recipe(*candidates, Region(KIND_REST)))
    for row, weights in enumerate(reached):
        np.testing.assert_array_equal(weights, fresh.weights(row))
    assert runner.reach_of(Region(KIND_WHOLE)) is None
    # Everything else is what the regions last run leave: here, the reds alone.
    alone = RegionRunner(document)
    alone.run(_recipe(reds, Region(KIND_REST)))
    np.testing.assert_array_equal(rest, alone.weights(1))
    if document.palette is None:
        assert runner.reach_of(indices) is None


def test_every_step_of_a_region_stays_inside_it():
    document = _sweep_rgba()
    original = document.active_layer.pixels.copy()
    coverage = _red_coverage(original)
    steps = (MacroStep("invert", {}), MacroStep("posterize", {}))

    runner = RegionRunner(document)
    results = runner.run(_recipe(Region(KIND_COLOUR, hue=REDS, steps=steps)))
    assert [step.refused for step in results[0].steps] == ["", ""]
    result = runner.final().active_layer.pixels

    np.testing.assert_array_equal(result[coverage == 0], original[coverage == 0])
    whole = ChainRunner(_sweep_rgba())
    whole.run(steps)
    everywhere = whole.final().active_layer.pixels
    np.testing.assert_array_equal(result[coverage == 255], everywhere[coverage == 255])
    assert not np.array_equal(everywhere[coverage == 0], original[coverage == 0])


@pytest.mark.parametrize("make", list(SWEEPS.values()), ids=list(SWEEPS))
def test_a_recipe_commits_exactly_what_it_previews(make):
    document = make()
    history_before = tuple(document.history.undo_items())
    layers_before = list(document.layers)
    pixels_before = document.active_layer.pixels.copy()
    palette_before = document.palette
    selection_before = document.selection

    runner = RegionRunner(document)
    results = runner.run(_reds_and_rest())
    assert runner.refusal == "" and all(result is not None for result in results)
    final = runner.final()

    # A preview run leaves the real document alone.
    assert document.history.undo_items() == history_before
    assert all(a is b for a, b in zip(document.layers, layers_before))
    np.testing.assert_array_equal(document.active_layer.pixels, pixels_before)
    assert document.palette is palette_before
    assert document.selection is selection_before
    assert final.selection is selection_before

    target = make()
    outcome = commit_recipe(target, _reds_and_rest())
    assert outcome.completed and outcome.applied == 2
    np.testing.assert_array_equal(target.active_layer.pixels, final.active_layer.pixels)
    if target.palette is not None:
        np.testing.assert_array_equal(target.palette.entries, final.palette.entries)
        assert target.palette.trns_length == final.palette.trns_length
        np.testing.assert_array_equal(target.active_layer.pixels, pixels_before)
    else:
        assert not np.array_equal(target.active_layer.pixels, pixels_before)
    items = target.history.undo_items()
    assert len(items) == len(history_before) + 1
    assert items[-1].description == TITLE
    target.history.undo(target)
    np.testing.assert_array_equal(target.active_layer.pixels, pixels_before)
    if palette_before is not None:
        np.testing.assert_array_equal(target.palette.entries, palette_before.entries)


def test_a_users_selection_narrows_every_region():
    document = _sweep_feathered()
    original = document.active_layer.pixels.copy()
    runner = RegionRunner(document)
    runner.run(_reds_and_rest())
    result = runner.final().active_layer.pixels
    # Coverage, not `to_mask`: that is the 50% shape, and the 64 row is selected.
    outside = document.selection.filled_coverage_window(document.rect) == 0
    assert outside.any()
    np.testing.assert_array_equal(result[outside], original[outside])
    assert not np.array_equal(result[~outside], original[~outside])


@pytest.mark.parametrize("make", [_sweep_rgba, _sweep_indexed], ids=["truecolour", "indexed"])
def test_every_region_is_measured_on_the_starting_image(make):
    """Reds to blue, then blues to green: measured on what the reds region
    left, the second region would take the new blues on to green as well."""
    document = make()
    recipe = _recipe(
        Region(KIND_COLOUR, name="Reds", hue=REDS, quick=Quick(hue=-120)),
        Region(KIND_COLOUR, name="Blues", hue=BLUES, quick=Quick(hue=-120)),
    )
    runner = RegionRunner(document)
    runner.run(recipe)
    final = runner.final()
    if document.palette is None:
        was, now = document.active_layer.pixels[0], final.active_layer.pixels[0]
    else:
        was, now = document.palette.entries[:36], final.palette.entries[:36]
    # Column 0 of the vivid row is pure red, column 24 pure blue.
    assert tuple(was[0][:3]) == (255, 0, 0) and tuple(was[24][:3]) == (0, 0, 255)
    assert now[0][2] > 200 and now[0][1] < 60
    assert now[24][1] > 200 and now[24][2] < 60


@pytest.mark.parametrize("make", list(SWEEPS.values()), ids=list(SWEEPS))
def test_a_whole_image_recipe_is_exactly_the_chain(make):
    chain = ChainRunner(make())
    chain.run(_chain())
    expected = chain.final()

    recipe = as_recipe(_chain())
    assert plain_chain(recipe) == _chain()
    runner = RegionRunner(make())
    results = runner.run(recipe)
    assert [step.refused for step in results[0].steps] == ["", "", ""]
    final = runner.final()
    np.testing.assert_array_equal(final.active_layer.pixels, expected.active_layer.pixels)
    if expected.palette is not None:
        np.testing.assert_array_equal(final.palette.entries, expected.palette.entries)


def test_whole_image_reaches_a_transparent_pixel_and_a_colour_range_does_not():
    def make():
        document = _sweep_rgba()
        document.active_layer.pixels[0, 0, 3] = 0
        return document

    invert = (MacroStep("invert", {}),)
    whole = RegionRunner(make())
    # The second region makes this a region recipe, not a plain chain.
    whole.run(_recipe(Region(KIND_WHOLE, steps=invert), Region(KIND_COLOUR, hue=BLUES)))
    assert tuple(whole.final().active_layer.pixels[0, 0]) == (0, 255, 255, 0)

    reds = RegionRunner(make())
    reds.run(_recipe(Region(KIND_COLOUR, hue=REDS, steps=invert)))
    assert tuple(reds.final().active_layer.pixels[0, 0]) == (255, 0, 0, 0)
    dark_red = tuple(make().active_layer.pixels[2, 0, :3])
    assert tuple(reds.final().active_layer.pixels[2, 0, :3]) != dark_red


def test_quick_sliders_compile_only_active_groups_in_order_before_the_listed_steps():
    step = MacroStep("levels", {"rgb_gamma": 1.2})
    hue = MacroStep("hue_saturation", {"hue": 30, "saturation": 0, "lightness": -10})
    tone = MacroStep("brightness_contrast", {"brightness": -40, "contrast": 20})
    for sliders, expected in (
        (Quick(), ()),
        (Quick(hue=30, lightness=-10), (hue,)),
        (Quick(brightness=-40, contrast=20), (tone,)),
        (
            Quick(brightness=10),
            (MacroStep("brightness_contrast", {"brightness": 10, "contrast": 0}),),
        ),
        (
            Quick(contrast=-10),
            (MacroStep("brightness_contrast", {"brightness": 0, "contrast": -10}),),
        ),
        (Quick(hue=30, lightness=-10, brightness=-40, contrast=20), (hue, tone)),
    ):
        assert quick_steps(sliders) == expected
        assert compile_steps(Region(KIND_WHOLE, quick=sliders, steps=(step,))) == (*expected, step)


def test_only_one_enabled_whole_image_region_is_a_plain_chain():
    quick = Region(KIND_WHOLE, quick=Quick(hue=30, brightness=-40))
    assert plain_chain(_recipe(quick)) == compile_steps(quick)
    assert plain_chain(_recipe(quick, Region(KIND_REST))) is None
    assert plain_chain(_recipe(quick, Region(KIND_REST, enabled=False))) == compile_steps(quick)
    assert plain_chain(_recipe(Region(KIND_REST))) is None


@pytest.mark.parametrize("kind", [KIND_INDICES, KIND_COLOUR])
def test_indexed_quick_tone_changes_only_reached_entries_and_undo_restores_them(kind):
    document = _sweep_indexed()
    indices = document.active_layer.pixels.copy()
    original = document.palette.entries.copy()
    region = Region(kind, first_index=3, last_index=8, quick=Quick(brightness=40, contrast=20))
    outcome = commit_recipe(document, _recipe(region))
    assert outcome.completed and outcome.applied == 1

    reached = [3, 4, 6, 7, 8] if kind == KIND_INDICES else np.flatnonzero(original[:, 3])
    expected = original.copy()
    expected[reached, :3] = adjust(original[reached, :3], 40, 20)
    np.testing.assert_array_equal(document.palette.entries, expected)
    np.testing.assert_array_equal(np.flatnonzero((expected != original).any(axis=1)), reached)
    assert document.palette.trns_length == 6
    np.testing.assert_array_equal(document.active_layer.pixels, indices)
    assert [item.description for item in document.history.undo_items()] == [TITLE]
    document.history.undo(document)
    np.testing.assert_array_equal(document.palette.entries, original)
    np.testing.assert_array_equal(document.active_layer.pixels, indices)


def test_both_quick_groups_blend_through_the_truecolour_region_separately():
    document = _sweep_rgba()
    reference = _sweep_rgba()
    coverage = _red_coverage(reference.active_layer.pixels)
    assert ((coverage > 0) & (coverage < 255)).any()
    reference.selection = Selection.from_coverage(reference.rect, coverage)
    steps = (
        MacroStep("hue_saturation", {"hue": 100}),
        MacroStep("brightness_contrast", {"brightness": 40, "contrast": 20}),
    )
    assert replay(as_macro(steps), reference).applied == 2
    quick = Quick(hue=100, brightness=40, contrast=20)
    outcome = commit_recipe(document, _recipe(Region(KIND_COLOUR, hue=REDS, quick=quick)))
    assert outcome.completed and outcome.applied == 2
    np.testing.assert_array_equal(document.active_layer.pixels, reference.active_layer.pixels)


def test_a_second_quick_step_refusal_is_named_not_numbered():
    operations = dict(OPERATIONS.items())
    del operations["brightness_contrast"]
    document = _sweep_rgba()
    region = Region(KIND_COLOUR, quick=Quick(hue=30, contrast=20))
    outcome = commit_recipe(document, _recipe(region), operations)
    assert outcome.refused_at == 1
    assert outcome.reason == (
        "Region 1 (Colour range): Quick adjust: brightness_contrast is not an operation this "
        "program has"
    )
    assert not document.history.can_undo


class _IndexWriter(Operation):
    """An addon filed under Colour that rewrites an index, which no region
    can blend."""

    name = "index_writer"
    title = "Index Writer"
    menu = MENU_ADJUSTMENTS
    category = CATEGORY_COLOUR

    def apply(self, document, values):
        layer = document.active_layer
        before = layer.clone_content()
        layer.pixels[0, 0] = (int(layer.pixels[0, 0]) + 1) % len(document.palette)
        layer.touch()
        commands.record_snapshot(document, before, document.active_index, description="Index")
        return True


def test_a_step_that_writes_indices_is_refused_in_a_region_recipe():
    operations = dict(OPERATIONS, index_writer=_IndexWriter)
    step = MacroStep("index_writer", {})
    document = _sweep_indexed()
    indices = document.active_layer.pixels.copy()

    runner = RegionRunner(document, operations=operations)
    results = runner.run(_recipe(Region(KIND_WHOLE, steps=(step,)), Region(KIND_REST)))
    assert results[0].refused == f"Step 1 (Index Writer): {WROTE_INDICES}"
    assert results[1] is None
    assert runner.refusal == f"Region 1 (Whole image): Step 1 (Index Writer): {WROTE_INDICES}"
    np.testing.assert_array_equal(runner.final().active_layer.pixels, indices)

    outcome = commit_recipe(
        document, _recipe(Region(KIND_INDICES, steps=(step,))), operations=operations
    )
    assert not outcome.completed and WROTE_INDICES in outcome.reason
    np.testing.assert_array_equal(document.active_layer.pixels, indices)
    assert not document.history.can_undo

    # A plain chain commits as a macro replay, which holds an index edit fine.
    plain = RegionRunner(_sweep_indexed(), operations=operations)
    assert plain.run(_recipe(Region(KIND_WHOLE, steps=(step,))))[0].refused == ""

    # `commit_recipe` writes only the palette, so there the same chain is
    # refused rather than committed with the index edit dropped.
    whole = _recipe(Region(KIND_WHOLE, steps=(MacroStep("invert", {}), step)))
    palette = document.palette
    outcome = commit_recipe(document, whole, operations=operations)
    assert not outcome.completed and WROTE_INDICES in outcome.reason
    assert document.palette is palette and not document.history.can_undo
    np.testing.assert_array_equal(document.active_layer.pixels, indices)


def test_everything_else_leaves_what_cannot_be_seen():
    """A transparent entry or pixel is no colour region's, and so is not the
    remainder's either: its RGB survives, as a round trip of the file needs."""
    rest = _recipe(
        Region(KIND_COLOUR, name="Reds", hue=REDS, quick=Quick(hue=120)),
        Region(KIND_REST, steps=(MacroStep("invert", {}),)),
    )
    indexed = _sweep_indexed()
    before = indexed.palette.entries.copy()
    runner = RegionRunner(indexed)
    runner.run(rest)
    after = runner.final().palette.entries
    np.testing.assert_array_equal(after[5], before[5])
    assert runner.weights(1)[5] == 0 and runner.weights(1)[18] == 1
    assert not np.array_equal(after[18], before[18])

    truecolour = _sweep_rgba()
    truecolour.active_layer.pixels[1, 20, 3] = 0
    start = truecolour.active_layer.pixels.copy()
    runner = RegionRunner(truecolour)
    runner.run(rest)
    assert runner.weights(1)[1, 20] == 0 and runner.weights(1)[1, 21] == 255
    np.testing.assert_array_equal(runner.final().active_layer.pixels[1, 20], start[1, 20])


def test_a_region_that_cannot_run_here_refuses_with_its_reason():
    indices = _recipe(Region(KIND_INDICES, first_index=0, last_index=3, quick=Quick(hue=40)))
    runner = RegionRunner(_sweep_rgba())
    assert runner.run(indices)[0].refused == NEEDS_INDEXED
    assert runner.refusal == f"Region 1 (Palette indices): {NEEDS_INDEXED}"
    outcome = commit_recipe(_sweep_rgba(), indices)
    assert outcome.refused_at == 0 and NEEDS_INDEXED in outcome.reason

    selected = _sweep_indexed()
    selected.selection = Selection.from_rect(Rect(0, 0, 2, 2))
    palette = selected.palette
    outcome = commit_recipe(selected, _reds_and_rest())
    assert SELECTION_ON_INDEXED_REASON in outcome.reason
    assert selected.palette is palette and not selected.history.can_undo


def test_palette_indices_recolour_a_run_of_entries():
    document = _sweep_indexed()
    before = document.palette.entries.copy()
    outcome = commit_recipe(
        document,
        _recipe(
            Region(KIND_INDICES, first_index=3, last_index=8, steps=(MacroStep("invert", {}),))
        ),
    )
    assert outcome.completed
    after = document.palette.entries
    inside = [3, 4, 6, 7, 8]
    np.testing.assert_array_equal(after[inside, :3], 255 - before[inside, :3])
    np.testing.assert_array_equal(after[5], before[5])
    np.testing.assert_array_equal(after[9:], before[9:])
    np.testing.assert_array_equal(after[:3], before[:3])


def test_an_empty_region_is_skipped_and_the_rest_still_run():
    document = _sweep_rgba()
    document.active_layer.pixels[..., :3] = document.active_layer.pixels[..., 2:3]
    original = document.active_layer.pixels.copy()
    runner = RegionRunner(document)
    results = runner.run(_reds_and_rest())
    assert results[0].skipped == NO_PIXELS and results[0].steps == ()
    assert results[1].skipped == "" and results[1].steps[0].changed
    assert runner.refusal == ""
    assert runner.chain(0) is None and runner.chain(1) is not None
    assert not np.array_equal(runner.final().active_layer.pixels, original)


def test_a_region_that_is_off_does_nothing_and_leaves_everything_else_more():
    document = _sweep_rgba()
    both = RegionRunner(document)
    both.run(_reds_and_rest())
    recipe = _reds_and_rest()
    off = _recipe(
        Region(KIND_COLOUR, name="Reds", hue=REDS, quick=Quick(hue=120), enabled=False),
        recipe.regions[1],
    )
    runner = RegionRunner(document)
    results = runner.run(off)
    assert results[0] is None and results[1] is not None
    assert runner.weights(0) is None
    np.testing.assert_array_equal(runner.weights(1), 255)
    assert (both.weights(1) < 255).any()


def _counting(monkeypatch) -> list[int]:
    """The recipe row of every region the runner executes from here on."""
    ran: list[int] = []
    real = RegionRunner._run_region

    def counted(self, slot, before):
        ran.append(slot.row)
        return real(self, slot, before)

    monkeypatch.setattr(RegionRunner, "_run_region", counted)
    return ran


def _three(second: Region, rest_first: bool = False) -> Recipe:
    regions = [
        Region(KIND_COLOUR, name="Reds", hue=REDS, quick=Quick(hue=120)),
        second,
        Region(KIND_WHOLE, steps=(MacroStep("levels", {"rgb_gamma": 1.3}),)),
    ]
    if rest_first:
        regions[0] = Region(KIND_REST, quick=Quick(lightness=20))
    return _recipe(*regions)


@pytest.mark.parametrize("make", [_sweep_rgba, _sweep_indexed], ids=["truecolour", "indexed"])
def test_an_edit_reruns_from_its_region_or_from_everything_else(make, monkeypatch):
    blues = Region(KIND_COLOUR, name="Blues", hue=BLUES, quick=Quick(hue=60))
    wide = HueRangeBounds(200, 280, 30, 30)
    wider = Region(KIND_COLOUR, name="Blues", hue=wide, quick=Quick(hue=60))
    restepped = Region(KIND_COLOUR, name="Blues", hue=BLUES, quick=Quick(hue=-60))

    runner = RegionRunner(make())
    runner.run(_three(blues))
    ran = _counting(monkeypatch)
    runner.run(_three(blues))
    assert ran == []
    runner.run(_three(wider))
    assert ran == [1, 2]
    ran.clear()
    runner.run(_three(restepped))
    assert ran == [1, 2]
    fresh = RegionRunner(make())
    fresh.run(_three(restepped))
    np.testing.assert_array_equal(
        runner.final().active_layer.pixels, fresh.final().active_layer.pixels
    )

    # With Everything else above it, a criterion change reaches back to it.
    ran.clear()
    runner = RegionRunner(make())
    runner.run(_three(blues, rest_first=True))
    left_before = runner.weights(0).copy()
    ran.clear()
    runner.run(_three(wider, rest_first=True))
    assert ran == [0, 1, 2]
    assert not np.array_equal(runner.weights(0), left_before)
    # A change to steps alone leaves what Everything else reaches as it was.
    ran.clear()
    restepped_wider = Region(KIND_COLOUR, name="Blues", hue=wider.hue, quick=Quick(hue=-60))
    runner.run(_three(restepped_wider, rest_first=True))
    assert ran == [1, 2]
    fresh = RegionRunner(make())
    fresh.run(_three(restepped_wider, rest_first=True))
    np.testing.assert_array_equal(
        runner.final().active_layer.pixels, fresh.final().active_layer.pixels
    )
    if fresh.final().palette is not None:
        np.testing.assert_array_equal(runner.final().palette.entries, fresh.final().palette.entries)


def _ten_regions() -> Recipe:
    regions = []
    for index in range(10):
        start = index * 36
        regions.append(
            Region(
                KIND_COLOUR,
                name=f"R{index}",
                hue=HueRangeBounds(start, start + 30, 10, 10),
                steps=(
                    MacroStep("hue_saturation", {"hue": 25}),
                    MacroStep("levels", {"rgb_gamma": 1.1}),
                    MacroStep("hue_saturation", {"saturation": 10}),
                ),
            )
        )
    return _recipe(*regions)


def test_one_byte_budget_covers_every_region(monkeypatch):
    make = _sweep_rgba
    layer_bytes = make().active_layer.pixels.nbytes
    coverage_bytes = layer_bytes // 4
    cap = 10 * coverage_bytes + 3 * layer_bytes
    runner = RegionRunner(make(), byte_cap=cap)
    peaks = []
    real = RegionRunner._run_region
    monkeypatch.setattr(
        RegionRunner,
        "_run_region",
        lambda self, slot, before: peaks.append(self.held_bytes()) or real(self, slot, before),
    )
    results = runner.run(_ten_regions())
    assert all(result is not None and not result.skipped for result in results)
    assert max(peaks) <= cap
    assert runner.held_bytes() <= cap
    assert runner._slots[0].state is None and runner._slots[9].state is not None

    roomy = RegionRunner(make())
    roomy.run(_ten_regions())
    assert roomy.held_bytes() > cap
    np.testing.assert_array_equal(
        runner.final().active_layer.pixels, roomy.final().active_layer.pixels
    )
    # A dropped region is rebuilt to the same state when its chain is asked for.
    np.testing.assert_array_equal(
        runner.chain(2).state_before(1).active_layer.pixels,
        roomy.chain(2).state_before(1).active_layer.pixels,
    )


def test_a_refusing_step_leaves_the_commit_target_untouched():
    for make in (_sweep_rgba, _sweep_indexed):
        document = make()
        pixels = document.active_layer.pixels.copy()
        palette = document.palette
        recipe = _recipe(
            Region(KIND_COLOUR, name="Reds", hue=REDS, quick=Quick(hue=120)),
            Region(
                KIND_REST, quick=Quick(lightness=5, contrast=20), steps=(MacroStep("blur", {}),)
            ),
        )
        outcome = commit_recipe(document, recipe)
        assert not outcome.completed
        assert outcome.refused_at == 3
        assert outcome.reason.startswith("Region 2 (Everything else): Step 1 (")
        assert "not a colour or tone adjustment" in outcome.reason
        np.testing.assert_array_equal(document.active_layer.pixels, pixels)
        assert document.palette is palette
        assert not document.history.can_undo


def test_a_locked_layer_refuses_before_anything_is_written():
    document = _sweep_rgba()
    document.active_layer.locked = True
    pixels = document.active_layer.pixels.copy()
    outcome = commit_recipe(document, _reds_and_rest())
    assert not outcome.completed and outcome.refused_at == 0
    assert outcome.reason.startswith("Region 1 (Reds): Quick adjust: ")
    np.testing.assert_array_equal(document.active_layer.pixels, pixels)
    assert not document.history.can_undo


def test_a_recipe_that_changes_nothing_records_nothing():
    document = _sweep_rgba()
    outcome = commit_recipe(document, _recipe(Region(KIND_COLOUR, hue=REDS), Region(KIND_REST)))
    assert outcome.completed and outcome.applied == 0
    assert not document.history.can_undo
