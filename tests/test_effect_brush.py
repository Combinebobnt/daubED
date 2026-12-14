"""The Effect Brush: a stroke that paints an operation's result.

**The oracle this file is built around**: a full-strength, full-hardness
stroke covering the whole canvas must leave exactly the bytes the operation's
own `apply` leaves on a copy, for every operation the brush offers. The
fixture mixes opaque, clear and partly clear noise, and every case is checked
to have changed the image, so a brush that painted nothing cannot pass.
"""

from __future__ import annotations

import numpy as np
import pytest

import daubed.tools.effect_brush as effect_brush_module
import daubed.tools.stroke as stroke_module
from daubed.core.document import Document
from daubed.core.geometry import Rect, Size, Symmetry
from daubed.core.history.scratch import (
    CLONE_THRESHOLD_BYTES,
    TILE_SIZE,
    CloneScratch,
    TileScratch,
)
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.core.progress import NULL_PROGRESS
from daubed.core.registry import ShadowedNameError
from daubed.core.selection import Selection
from daubed.core.stamp import TIP_SQUARE, blend_through, dab_coverage
from daubed.core.transform import PointF
from daubed.ops import OPERATION_REGISTRY, OPERATIONS
from daubed.ops.base import MENU_EFFECTS, Operation
from daubed.tools.base import ToolContext
from daubed.tools.effect_brush import (
    DEFAULT_EFFECT,
    FIXED_EFFECTS,
    FIXED_PREFIX,
    INDEXED_ALPHA_EFFECT,
    INDEXED_NO_ENTRY,
    NOT_BRUSHABLE,
    EffectBrushTool,
    brushable,
    effect_choices,
)
from daubed.tools.stroke import MAX_SIZE

#: Larger than a tile and not a multiple of one, so a whole-canvas stroke
#: crosses tile seams and ends in clipped edge tiles.
SIZE = Size(200, 150)
assert SIZE.w > TILE_SIZE and SIZE.w % TILE_SIZE and SIZE.h % TILE_SIZE

#: One zigzag at the largest Square dab that covers every pixel of `SIZE`.
ZIGZAG = ((0, 32), (199, 32), (199, 97), (0, 97), (0, 149), (199, 149))

#: Values that move the image, for each operation whose defaults leave it as
#: it is. Without them the oracle would compare two untouched copies.
NUDGED: dict[str, dict] = {
    "brightness_contrast": {"brightness": 40},
    "channel_mixer": {"red_red": 40},
    "color_balance": {"cyan_red": 60},
    "colour_key": {"tolerance": 60},
    "curves": {
        "curve": {
            **OPERATIONS["curves"]().options["curve"],
            "channels": {
                **OPERATIONS["curves"]().options["curve"]["channels"],
                "red": ((0, 0), (128, 200), (255, 255)),
            },
        }
    },
    "exposure": {"exposure": 1.0},
    "hue_saturation": {"hue": 60},
    "levels": {"rgb_gamma": 2.0},
    "local_contrast": {"amount": 60},
    "panel_shift": {"dx": 17, "dy": 5},
    "match_colours": {
        "reference": (180.0, 120.0, 60.0, 900.0, 300.0, 0.0, 400.0, 0.0, 100.0),
    },
    "perspective_3d": {"tilt_x": 20},
    "shift_to_target": {"match_hue": True, "hue": 200},
    "rgb_split": {"red_shift": 5},
    "shadows_highlights": {"shadows": 60},
    "skew": {"angle_x": 20},
    "vibrance": {"amount": 60},
    "vignette": {"amount": 60},
    "white_balance": {"temperature": 1.0},
}


def noise_rgba(w: int = SIZE.w, h: int = SIZE.h) -> np.ndarray:
    pixels = np.random.default_rng(11).integers(0, 256, (h, w, 4), dtype=np.uint8)
    pixels[: h // 4, :, 3] = 255
    pixels[h // 4 : h // 3, :, 3] = 0
    # A flat patch holding one stray pixel, for the effects that only move
    # an island of exact colour.
    pixels[4:16, 4:16] = (10, 200, 90, 255)
    pixels[9, 9] = (250, 0, 0, 255)
    return pixels


def make_doc(pixels: np.ndarray | None = None) -> Document:
    pixels = noise_rgba() if pixels is None else pixels.copy()
    size = Size(pixels.shape[1], pixels.shape[0])
    return Document(
        size=size, kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels, name="L0")]
    )


def operation_at(name: str):
    """The operation `name` holding its nudged values, clamped by its schema."""
    operation = OPERATIONS[name]()
    for option, value in NUDGED.get(name, {}).items():
        operation.set_option(option, value)
    return operation


def context_for(doc: Document, operation=None) -> tuple[ToolContext, list[str]]:
    said: list[str] = []
    ctx = ToolContext(document=doc, show_status=said.append)
    if operation is not None:
        ctx.operation_values = lambda name: (
            (operation, operation.options) if name == operation.name else None
        )
    return ctx, said


def brush(**options) -> EffectBrushTool:
    tool = EffectBrushTool()
    for name, value in options.items():
        tool.set_option(name, value)
    return tool


def covering_brush(name: str) -> EffectBrushTool:
    return brush(effect=name, size=MAX_SIZE, tip=TIP_SQUARE, hardness=100)


def stroke(tool, ctx, points) -> None:
    tool.on_press(ctx, *points[0])
    for x, y in points[1:]:
        tool.on_move(ctx, x, y)
    tool.on_release(ctx, *points[-1])


def applied(operation, doc: Document) -> bool:
    extra = (NULL_PROGRESS,) if operation.long_running else ()
    return operation.apply(doc, operation.options, *extra)


def _runs_on_the_fixture(name: str) -> bool:
    return operation_at(name).can_run(make_doc()).enabled


#: Filtered at collection rather than skipped: an operation needing a palette
#: or a selection the fixture lacks has its own tests, and a skip here would
#: move the suite's skip count.
ORACLE_EFFECTS = tuple(
    name for name, _label in effect_choices()
    if OPERATION_REGISTRY.is_builtin(name) and _runs_on_the_fixture(name)
)


def test_the_oracle_covers_almost_every_offered_builtin():
    offered = {
        name for name, _label in effect_choices() if OPERATION_REGISTRY.is_builtin(name)
    }
    # Each refuses the truecolour fixture: they need an indexed image.
    assert offered - set(ORACLE_EFFECTS) == {"quantize", "apply_colormap", "apply_translation"}
    # A renamed or removed operation must not leave a dead entry behind.
    assert set(NUDGED) <= set(ORACLE_EFFECTS)


@pytest.mark.parametrize("name", ORACLE_EFFECTS)
def test_a_whole_canvas_stroke_is_the_operations_own_result(name):
    operation = operation_at(name)
    reference = make_doc()
    assert applied(operation, reference), "the values must move the image"
    assert (reference.layers[0].pixels != noise_rgba()).any()

    doc = make_doc()
    ctx, said = context_for(doc, operation)
    stroke(covering_brush(name), ctx, ZIGZAG)

    assert said == []
    np.testing.assert_array_equal(doc.layers[0].pixels, reference.layers[0].pixels)


# ----------------------------------------------------------------------
# What is offered
# ----------------------------------------------------------------------


def test_the_effect_list_is_the_previewing_per_layer_operations_by_label():
    choices = effect_choices()[len(FIXED_EFFECTS):]
    names = [name for name, _label in choices]
    labels = [label for _name, label in choices]

    assert labels == sorted(labels, key=str.casefold)
    assert not any(label.endswith(".") for label in labels)
    assert DEFAULT_EFFECT in names
    # A window effect and a colour transform are in; an operation writing
    # every frame is not, though it previews.
    assert {"blur", "invert", "clouds", "vanishing_point"} <= set(names)
    assert not OPERATIONS["frame_hue_shift"].per_layer
    assert not set(names) & {"frame_jitter", "frame_hue_shift", "frame_gradient_map"}
    assert all(brushable(OPERATIONS[name]) for name in names)


def test_an_operation_whose_first_tile_renders_the_whole_layer_is_left_out():
    """Each of them previews, so only the exclusion keeps it off."""
    assert set(NOT_BRUSHABLE) == {
        "extremes_gradient", "relight", "remove_background", "simplify_regions", "smart_fill",
    }
    names = [name for name, _label in effect_choices()]
    for name in NOT_BRUSHABLE:
        cls = OPERATIONS[name]
        assert cls.preview_window is not Operation.preview_window
        assert name not in names


def test_an_operation_registered_later_joins_the_list():
    class LateEffect(Operation):
        name = "late_effect_brush_probe"
        title = "Aardvark Late..."
        status_tip = "A probe."
        menu = MENU_EFFECTS

        def preview_window(self, values, document):
            return lambda rect: document.active_layer.pixels[rect.slices()]

        def apply(self, document, values):
            return False

    before = effect_choices()
    OPERATION_REGISTRY.register(LateEffect)
    try:
        assert (LateEffect.name, "Aardvark Late") in effect_choices()
        assert len(effect_choices()) == len(before) + 1
        assert brush(effect=LateEffect.name).option("effect") == LateEffect.name
    finally:
        OPERATION_REGISTRY.reset_addons()
    assert effect_choices() == before


# ----------------------------------------------------------------------
# The effect reads the layer as it was at the press
# ----------------------------------------------------------------------


def test_a_blur_stroke_does_not_depend_on_its_direction_or_on_crossing_itself():
    def painted(points):
        doc = make_doc()
        ctx, _said = context_for(doc)
        stroke(brush(effect="blur", size=31, hardness=100), ctx, points)
        return doc.layers[0].pixels

    forward = painted(((20, 70), (180, 70)))
    backward = painted(((180, 70), (20, 70)))
    doubled = painted(((20, 70), (180, 70), (20, 70), (180, 70)))

    assert (forward != noise_rgba()).any()
    np.testing.assert_array_equal(forward, backward)
    np.testing.assert_array_equal(forward, doubled)


@pytest.mark.parametrize("tile_scratch", [False, True])
def test_a_window_effect_is_built_against_a_frozen_copy_of_the_layer(tile_scratch):
    """Whichever scratch the stroke opens, the render must not see its writes."""
    side = 1024 if tile_scratch else 160
    pixels = noise_rgba(side, side)
    doc = make_doc(pixels)
    assert (doc.layers[0].pixels.nbytes >= CLONE_THRESHOLD_BYTES) == tile_scratch
    seen = []

    class Probe(Operation):
        name = "frozen_probe"
        title = "Frozen Probe"
        status_tip = "A probe."
        menu = MENU_EFFECTS

        def preview_window(self, values, document):
            layer = document.active_layer

            def render(rect):
                seen.append((rect, layer.pixels[rect.slices()].copy()))
                return 255 - layer.pixels[rect.slices()]

            return render

        def apply(self, document, values):
            return False

    OPERATION_REGISTRY.register(Probe)
    try:
        ctx, said = context_for(doc)
        tool = brush(effect=Probe.name, size=9, hardness=100)
        tool.on_press(ctx, 10, 10)
        assert isinstance(tool._scratch, TileScratch if tile_scratch else CloneScratch)
        # A second tile, first rendered after the first tile was written.
        tool.on_move(ctx, 10, 140)
        # Back over both, evicted so they render again.
        tool._tiles.clear()
        tool.on_move(ctx, 10, 10)
        tool.on_release(ctx, 10, 10)
    finally:
        OPERATION_REGISTRY.reset_addons()

    assert said == []
    assert (doc.layers[0].pixels != pixels).any()
    # Both tiles once, then both again after the stroke had written them.
    assert [rect.y // TILE_SIZE for rect, _window in seen[:2]] == [0, 1]
    assert len(seen) == 4
    for rect, window in seen:
        # A render is only ever asked for a rect inside the document.
        assert 0 <= rect.x and 0 <= rect.y and rect.right <= side and rect.bottom <= side
        np.testing.assert_array_equal(window, pixels[rect.slices()])


def test_the_tile_scratch_path_paints_what_the_clone_path_paints(monkeypatch):
    pixels = noise_rgba(1024, 1024)
    points = ((100, 100), (300, 180), (140, 260))

    def painted():
        doc = make_doc(pixels)
        ctx, _said = context_for(doc)
        tool = brush(effect="blur", size=41)
        tool.on_press(ctx, *points[0])
        kind = type(tool._scratch)
        for x, y in points[1:]:
            tool.on_move(ctx, x, y)
        tool.on_release(ctx, *points[-1])
        return kind, doc.layers[0].pixels

    tiled_kind, tiled = painted()
    monkeypatch.setattr(
        stroke_module, "open_scratch", lambda layer: CloneScratch(layer.clone_content())
    )
    cloned_kind, cloned = painted()

    assert (tiled_kind, cloned_kind) == (TileScratch, CloneScratch)
    assert (tiled != pixels).any()
    np.testing.assert_array_equal(tiled, cloned)


def test_a_small_tile_cache_paints_what_an_unbounded_one_paints(monkeypatch):
    def painted():
        doc = make_doc()
        ctx, _said = context_for(doc)
        stroke(covering_brush("blur"), ctx, ZIGZAG + ZIGZAG[::-1])
        return doc.layers[0].pixels

    unbounded = painted()
    monkeypatch.setattr(effect_brush_module, "TILE_CACHE_CAP", 2)
    np.testing.assert_array_equal(painted(), unbounded)


def test_the_tile_cache_holds_no_more_than_its_cap(monkeypatch):
    monkeypatch.setattr(effect_brush_module, "TILE_CACHE_CAP", 2)
    doc = make_doc()
    ctx, _said = context_for(doc)
    tool = covering_brush("blur")
    tool.on_press(ctx, *ZIGZAG[0])
    for x, y in ZIGZAG[1:]:
        tool.on_move(ctx, x, y)
        assert 0 < len(tool._tiles) <= 2
    tool.on_cancel(ctx)


# ----------------------------------------------------------------------
# The selection
# ----------------------------------------------------------------------


def feathered() -> Selection:
    """A soft-edged blob: a hard core, a ramp, and clear outside."""
    yy, xx = np.mgrid[0 : SIZE.h, 0 : SIZE.w]
    distance = np.hypot(xx - 100, yy - 75)
    coverage = np.clip((60 - distance) * 12, 0, 255).astype(np.uint8)
    assert 0 < ((coverage > 0) & (coverage < 255)).sum()
    return Selection.from_coverage(Rect.from_size(SIZE), coverage)


@pytest.mark.parametrize("name", ["blur", "invert"])
@pytest.mark.parametrize(
    "select", [feathered, lambda: Selection.from_rect(Rect(30, 20, 110, 90))]
)
def test_a_selection_is_applied_once_whichever_kind_of_effect_paints(name, select):
    """Blur previews as a window, whose render feathers; Invert as a
    transform, whose does not. Clipping the dab by the feather on top of a
    render that already feathered would square the coverage."""
    operation = operation_at(name)
    reference = make_doc()
    reference.selection = select()
    assert applied(operation, reference)

    doc = make_doc()
    doc.selection = select()
    ctx, _said = context_for(doc, operation)
    stroke(covering_brush(name), ctx, ZIGZAG)

    np.testing.assert_array_equal(doc.layers[0].pixels, reference.layers[0].pixels)


@pytest.mark.parametrize("name", ["blur", "invert"])
@pytest.mark.parametrize(
    "select", [feathered, lambda: Selection.from_rect(Rect(60, 40, 80, 70))]
)
def test_a_stroke_wholly_outside_the_selection_records_nothing(name, select):
    doc = make_doc()
    doc.selection = select()
    ctx, _said = context_for(doc)
    stroke(brush(effect=name, size=9), ctx, ((5, 5), (30, 8)))

    np.testing.assert_array_equal(doc.layers[0].pixels, noise_rgba())
    assert not doc.history.can_undo


# ----------------------------------------------------------------------
# Coverage and Strength
# ----------------------------------------------------------------------


def test_a_soft_dab_blends_towards_the_effect_by_its_coverage():
    side, hardness, x, y = 21, 40, 60, 50
    before = noise_rgba()
    doc = make_doc()
    ctx, _said = context_for(doc)
    stroke(brush(effect="invert", size=side, hardness=hardness), ctx, ((x, y),))

    kernel = dab_coverage(side, hardness, False, "round")
    coverage = np.rint(kernel * 255.0).astype(np.uint8)
    assert ((coverage > 0) & (coverage < 255)).any()
    box = Rect(x - side // 2, y - side // 2, side, side)
    window = before[box.slices()]
    inverted = window.copy()
    inverted[..., :3] = 255 - inverted[..., :3]
    expected = before.copy()
    expected[box.slices()] = blend_through(window, inverted, coverage)

    np.testing.assert_array_equal(doc.layers[0].pixels, expected)


def test_strength_caps_one_stroke_and_a_second_goes_further():
    start = 60
    grey = np.full((40, 40, 4), 255, dtype=np.uint8)
    grey[..., :3] = start
    brighten = operation_at("brightness_contrast")

    def after(strokes: int, strength: int) -> int:
        doc = make_doc(grey)
        ctx, _said = context_for(doc, brighten)
        tool = brush(
            effect=brighten.name, size=9, tip=TIP_SQUARE, hardness=100, strength=strength
        )
        for _ in range(strokes):
            stroke(tool, ctx, ((20, 20),))
        return int(doc.layers[0].pixels[20, 20, 0])

    full, half, twice = after(1, 100), after(1, 50), after(2, 50)

    assert full > start + 10
    assert abs(half - (start + full) / 2) <= 1
    # The second stroke brightens what the first left, half way again.
    assert half < twice


# ----------------------------------------------------------------------
# History, cancel and refusals
# ----------------------------------------------------------------------


def test_a_stroke_is_one_history_item_named_for_its_effect():
    doc = make_doc()
    ctx, _said = context_for(doc)
    tool = brush(effect="blur", size=15)
    stroke(tool, ctx, ((20, 20), (120, 90), (40, 130)))

    assert len(doc.history.undo_items()) == 1
    assert doc.history.undo_description == "Effect Brush (Blur)"
    # The name is this stroke's alone.
    assert tool.history_description == "Effect Brush"
    doc.history.undo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, noise_rgba())


def test_cancel_puts_every_pixel_back_and_records_nothing():
    doc = make_doc()
    ctx, _said = context_for(doc)
    tool = brush(effect="blur", size=25)
    tool.on_press(ctx, 20, 20)
    tool.on_move(ctx, 150, 100)
    assert (doc.layers[0].pixels != noise_rgba()).any()
    tool.on_cancel(ctx)

    np.testing.assert_array_equal(doc.layers[0].pixels, noise_rgba())
    assert not doc.history.can_undo
    assert tool._operation is None and not tool._tiles


def _refused(doc, operation, name) -> tuple[EffectBrushTool, list[str]]:
    opened = []
    ctx, said = context_for(doc, operation)
    tool = brush(effect=name, size=9)
    real = stroke_module.open_scratch
    stroke_module.open_scratch = lambda layer: opened.append(layer) or real(layer)
    try:
        stroke(tool, ctx, ((20, 20), (60, 60)))
    finally:
        stroke_module.open_scratch = real
    assert opened == [], "a refused press must not clone the layer"
    return tool, said


class NothingToShow(Operation):
    """Offered, since it overrides a hook, yet all three hooks return None."""

    name = "nothing_to_show_probe"
    title = "Nothing To Show..."
    status_tip = "A probe."
    menu = MENU_EFFECTS

    def preview_window(self, values, document):
        return None

    def apply(self, document, values):
        return False


@pytest.fixture
def nothing_to_show():
    OPERATION_REGISTRY.register(NothingToShow)
    yield NothingToShow()
    OPERATION_REGISTRY.reset_addons()


def test_an_effect_with_nothing_to_show_refuses_before_any_scratch_opens(nothing_to_show):
    """Both shapes of nothing: no hook answers, or the colour transform is
    the identity an adjustment previews at values its `apply` declines."""
    identity = OPERATIONS["brightness_contrast"]()
    assert nothing_to_show.can_run(make_doc()).enabled

    for operation in (nothing_to_show, identity):
        doc = make_doc()
        _tool, said = _refused(doc, operation, operation.name)
        assert len(said) == 1 and "changes nothing" in said[0]
        np.testing.assert_array_equal(doc.layers[0].pixels, noise_rgba())
        assert not doc.history.can_undo


def test_an_operation_that_cannot_run_refuses_with_its_own_reason():
    """Quantize needs a palette this truecolour image never had."""
    doc = make_doc()
    operation = OPERATIONS["quantize"]()
    reason = operation.can_run(doc).reason
    assert reason

    _tool, said = _refused(doc, operation, "quantize")

    assert said == [reason]
    assert not doc.history.can_undo


def test_a_locked_layer_refuses_as_it_refuses_the_brush():
    doc = make_doc()
    doc.layers[0].locked = True

    _tool, said = _refused(doc, None, "blur")

    assert len(said) == 1
    np.testing.assert_array_equal(doc.layers[0].pixels, noise_rgba())


def test_a_refused_press_leaves_the_next_stroke_working(nothing_to_show):
    doc = make_doc()
    ctx, said = context_for(doc)
    tool = brush(effect=nothing_to_show.name, size=9)
    stroke(tool, ctx, ((20, 20),))
    assert len(said) == 1

    tool.set_option("effect", "invert")
    stroke(tool, ctx, ((20, 20),))

    assert doc.history.undo_description == "Effect Brush (Invert Colours)"


def test_an_effect_at_values_that_move_nothing_records_nothing():
    """Curves at a straight line is not the identity object the press
    refuses, so the stroke runs, and must not leave an empty undo step."""
    curves = OPERATIONS["curves"]()
    assert not applied(curves, make_doc())
    doc = make_doc()
    ctx, said = context_for(doc, curves)

    stroke(brush(effect="curves", size=25), ctx, ((20, 20), (120, 90)))

    assert said == []
    np.testing.assert_array_equal(doc.layers[0].pixels, noise_rgba())
    assert not doc.history.can_undo


def test_a_press_over_the_copy_limit_leaves_no_effect_latched():
    doc = make_doc()
    ctx, said = context_for(doc)
    ctx.symmetry = Symmetry(
        tile_horizontal=True, tile_vertical=True, interval_horizontal=1, interval_vertical=1
    )
    tool = brush(effect="blur", size=9)

    stroke(tool, ctx, ((20, 20), (60, 60)))

    assert len(said) == 1 and "copies" in said[0]
    assert tool._operation is None and not tool._ready
    assert tool.history_description == "Effect Brush"
    assert not doc.history.can_undo


def test_a_dab_between_pixels_clips_through_the_support_too():
    """Zoomed in and anti-aliased, dabs take `_stamp_fine`. Under a half
    selection the dab's solid middle must be the operation's own result,
    which feathers once; clipped by the coverage as well, it would be less."""
    half = Selection.from_coverage(
        Rect.from_size(SIZE), np.full((SIZE.h, SIZE.w), 128, dtype=np.uint8)
    )
    reference = make_doc()
    reference.selection = half
    assert applied(OPERATIONS["blur"](), reference)

    doc = make_doc()
    doc.selection = half
    ctx, _said = context_for(doc)
    ctx.scale = 8.0
    ctx.pointer = PointF(60.0, 50.0)
    tool = brush(effect="blur", size=31, hardness=100, antialias=True)
    tool.on_press(ctx, 60, 50)
    assert tool._fine
    tool.on_release(ctx, 60, 50)

    middle = Rect(52, 42, 16, 16).slices()
    assert (doc.layers[0].pixels[middle] != noise_rgba()[middle]).any()
    np.testing.assert_array_equal(
        doc.layers[0].pixels[middle], reference.layers[0].pixels[middle]
    )


# ----------------------------------------------------------------------
# Whose values
# ----------------------------------------------------------------------


@pytest.mark.parametrize("name, values", [
    ("blur", {"radius": 1}),
    ("vanishing_point", {"vanish_x": 31}),
])
def test_the_brush_paints_the_values_the_context_holds_for_the_operation(name, values):
    held = OPERATIONS[name]()
    for key, value in values.items():
        held.set_option(key, value)
    reference = make_doc()
    assert applied(held, reference)
    default = make_doc()
    assert applied(OPERATIONS[name](), default)
    assert (reference.layers[0].pixels != default.layers[0].pixels).any()

    with_values, without = make_doc(), make_doc()
    stroke(covering_brush(name), context_for(with_values, held)[0], ZIGZAG)
    stroke(covering_brush(name), context_for(without)[0], ZIGZAG)

    np.testing.assert_array_equal(with_values.layers[0].pixels, reference.layers[0].pixels)
    np.testing.assert_array_equal(without.layers[0].pixels, default.layers[0].pixels)
    assert len(with_values.history.undo_items()) == 1
    assert with_values.history.undo(with_values)
    np.testing.assert_array_equal(with_values.layers[0].pixels, noise_rgba())


# ----------------------------------------------------------------------
# Dodge, Burn and Sponge: fixed entries
# ----------------------------------------------------------------------


def fixed_operation(fixed):
    """A fresh instance of the fixed entry's operation at its values."""
    operation = OPERATIONS[fixed.operation]()
    for option, value in fixed.values.items():
        operation.set_option(option, value)
    return operation


def test_the_fixed_entries_lead_the_list_under_keys_no_operation_holds():
    choices = effect_choices()
    assert choices[: len(FIXED_EFFECTS)] == tuple(
        (fixed.key, fixed.label) for fixed in FIXED_EFFECTS
    )
    assert [fixed.label for fixed in FIXED_EFFECTS] == ["Dodge", "Burn", "Sponge"]
    offered = {name for name, _label in choices[len(FIXED_EFFECTS):]}
    for fixed in FIXED_EFFECTS:
        assert fixed.key.startswith(FIXED_PREFIX)
        assert fixed.key not in OPERATIONS
        assert fixed.operation in offered


def test_each_fixed_entry_holds_values_its_operation_takes_as_given():
    """Read through the schema, never clamped by it, and each on its own
    side of doing nothing: a retuned amount must not flip Dodge into Burn."""
    signs = {}
    for fixed in FIXED_EFFECTS:
        operation = fixed_operation(fixed)
        schema = {option.name for option in operation.options_schema()}
        assert set(fixed.values) <= schema
        for option, value in fixed.values.items():
            assert operation.option(option) == value
        (signs[fixed.label],) = (np.sign(value) for value in fixed.values.values())
        with pytest.raises(TypeError):
            fixed.values["probe"] = 1
    assert signs == {"Dodge": 1, "Burn": -1, "Sponge": -1}
    dodge, burn, _sponge = FIXED_EFFECTS
    assert dodge.operation == burn.operation


@pytest.mark.parametrize("fixed", FIXED_EFFECTS, ids=lambda fixed: fixed.label)
def test_a_fixed_entry_paints_its_own_values_whatever_the_operation_holds(fixed):
    """The context holds the same operation at other values, as a window
    whose Exposure was last run at -3 would. The fixed entry neither paints
    those nor moves them."""
    reference = make_doc()
    assert applied(fixed_operation(fixed), reference)

    held = OPERATIONS[fixed.operation]()
    (option,) = fixed.values
    value = fixed.values[option]
    held.set_option(option, type(value)(-value / 2))
    elsewhere = dict(held.options)
    other = make_doc()
    assert applied(held, other)
    assert (other.layers[0].pixels != reference.layers[0].pixels).any()

    doc = make_doc()
    ctx, said = context_for(doc, held)
    stroke(covering_brush(fixed.key), ctx, ZIGZAG)

    assert said == []
    np.testing.assert_array_equal(doc.layers[0].pixels, reference.layers[0].pixels)
    assert doc.history.undo_description == f"Effect Brush ({fixed.label})"
    assert held.options == elsewhere


def _luma(rgb: np.ndarray) -> np.ndarray:
    return rgb.astype(np.int64) @ np.array([299, 587, 114])


def _spread(rgb: np.ndarray) -> np.ndarray:
    return rgb.max(axis=-1) - rgb.min(axis=-1)


def test_dodge_lightens_burn_darkens_and_sponge_takes_colour_out():
    opaque = noise_rgba()
    opaque[..., 3] = 255
    before = opaque[..., :3].astype(np.int64)
    after = {}
    for fixed in FIXED_EFFECTS:
        doc = make_doc(opaque)
        stroke(covering_brush(fixed.key), context_for(doc)[0], ZIGZAG)
        after[fixed.label] = doc.layers[0].pixels[..., :3].astype(np.int64)
        assert (after[fixed.label] != before).any()

    assert (_luma(after["Dodge"]) >= _luma(before)).all()
    assert (_luma(after["Burn"]) <= _luma(before)).all()
    assert (_spread(after["Sponge"]) <= _spread(before)).all()


def test_dodge_on_indexed_moves_pixels_to_lighter_entries_of_their_alpha():
    dodge = FIXED_EFFECTS[0]
    doc = make_indexed()
    palette = doc.palette
    before = indexed_noise()

    ctx, said = context_for(doc)
    stroke(covering_brush(dodge.key), ctx, ZIGZAG)

    after = doc.layers[0].pixels
    entries = palette.entries
    assert said == []
    assert (after != before).any()
    np.testing.assert_array_equal(entries, indexed_palette().entries)
    targets = _targets(fixed_operation(dodge), doc)
    assert_same_remap(
        palette, targets, before, after, nearest_same_alpha(palette, targets)
    )
    # The nearest entry to a lighter colour is not always a lighter entry,
    # so the image as a whole is what must lighten.
    assert _luma(entries[after][..., :3]).mean() > _luma(entries[before][..., :3]).mean()
    assert doc.history.undo_description == "Effect Brush (Dodge)"


def test_an_operation_named_like_a_fixed_entry_is_listed_beside_it():
    """An addon may register "dodge": the fixed entry's key is prefixed, so
    each keeps its own row and the brush paints the one that was chosen. A
    title the fixed entry already goes by gains the operation's name, so the
    two rows and their undo steps read apart."""

    class AddonDodge(Operation):
        name = "dodge"
        title = "Dodge..."
        status_tip = "A probe."
        menu = MENU_EFFECTS

        def preview_window(self, values, document):
            pixels = document.active_layer.pixels
            return lambda rect: np.zeros_like(pixels[rect.slices()])

        def apply(self, document, values):
            return False

    dodge = FIXED_EFFECTS[0]
    OPERATION_REGISTRY.register(AddonDodge)
    try:
        choices = effect_choices()
        assert choices[0] == (dodge.key, "Dodge")
        assert ("dodge", "Dodge (dodge)") in choices
        addon, fixed = make_doc(), make_doc()
        stroke(covering_brush("dodge"), context_for(addon)[0], ZIGZAG)
        stroke(covering_brush(dodge.key), context_for(fixed)[0], ZIGZAG)
    finally:
        OPERATION_REGISTRY.reset_addons()

    assert not addon.layers[0].pixels.any()
    assert addon.history.undo_description == "Effect Brush (Dodge (dodge))"
    assert fixed.layers[0].pixels.any()
    assert fixed.history.undo_description == "Effect Brush (Dodge)"


@pytest.mark.parametrize("name", [FIXED_EFFECTS[0].key, FIXED_PREFIX + "anything"])
def test_an_operation_may_not_register_under_the_fixed_prefix(name):
    """The brush reads the Effect option as a fixed entry first, so such an
    operation would have a menu row and could never be painted."""

    class Squatter(Operation):
        title = "Squatter..."
        status_tip = "A probe."
        menu = MENU_EFFECTS

        def preview_window(self, values, document):
            return lambda rect: document.active_layer.pixels[rect.slices()]

        def apply(self, document, values):
            return False

    Squatter.name = name
    before = effect_choices()
    try:
        with pytest.raises(ShadowedNameError, match="reserved"):
            OPERATION_REGISTRY.register(Squatter)
    finally:
        OPERATION_REGISTRY.reset_addons()
    assert name not in OPERATIONS
    assert effect_choices() == before


# ----------------------------------------------------------------------
# Mirror painting
# ----------------------------------------------------------------------


def test_a_mirrored_dab_reveals_the_effect_at_its_own_position():
    """The twin shows the blur of what is under the twin, not a mirror image
    of the blur under the original."""
    reference = make_doc()
    assert applied(OPERATIONS["blur"](), reference)
    blurred = reference.layers[0].pixels
    before = noise_rgba()

    doc = make_doc()
    ctx, _said = context_for(doc)
    ctx.symmetry = Symmetry(horizontal=True)
    stroke(brush(effect="blur", size=9, tip=TIP_SQUARE, hardness=100), ctx, ((30, 70),))

    expected = before.copy()
    for box in (Rect(26, 66, 9, 9), Rect(SIZE.w - 1 - 34, 66, 9, 9)):
        expected[box.slices()] = blurred[box.slices()]
    assert (blurred[66:75, 165:174] != blurred[66:75, 26:35][:, ::-1]).any()
    np.testing.assert_array_equal(doc.layers[0].pixels, expected)


def test_a_tiled_dab_wraps_and_reveals_the_effect_where_it_lands():
    """The part of a dab past the right edge comes back in at the left, and
    shows the effect there as `apply` works it out: nothing is read across
    the seam."""
    reference = make_doc()
    assert applied(OPERATIONS["blur"](), reference)
    blurred = reference.layers[0].pixels
    before = noise_rgba()

    doc = make_doc()
    ctx, _said = context_for(doc)
    ctx.symmetry = Symmetry(tile_horizontal=True)
    stroke(brush(effect="blur", size=9, tip=TIP_SQUARE, hardness=100), ctx, ((198, 70),))

    expected = before.copy()
    for box in (Rect(194, 66, 6, 9), Rect(0, 66, 3, 9)):
        expected[box.slices()] = blurred[box.slices()]
    np.testing.assert_array_equal(doc.layers[0].pixels, expected)


# ----------------------------------------------------------------------
# Indexed images
# ----------------------------------------------------------------------

#: Not 0, so a zeroed or mis-filled buffer cannot pass for transparency.
TRANSPARENT = 5


def indexed_palette() -> Palette:
    """32 entries: one transparent, an opaque entry duplicating its colour,
    a pair of opaque duplicates, and four at half alpha."""
    entries = np.random.default_rng(23).integers(0, 256, (32, 4), dtype=np.uint8)
    entries[:, 3] = 255
    entries[TRANSPARENT, 3] = 0
    entries[9, :3] = entries[TRANSPARENT, :3]
    entries[12] = entries[3]
    entries[20:24, 3] = 128
    return Palette(entries=entries, trns_length=32)


def indexed_noise() -> np.ndarray:
    pixels = np.random.default_rng(29).integers(0, 32, (SIZE.h, SIZE.w), dtype=np.uint8)
    pixels[40:60, :] = TRANSPARENT
    pixels[4:16, 4:16] = 7
    pixels[9, 9] = 2
    return pixels


def make_indexed() -> Document:
    return Document(
        size=SIZE,
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=indexed_noise(), name="L0")],
        palette=indexed_palette(),
    )


def _indexed_kind(name: str) -> str:
    """How the brush answers builtin `name` on the indexed fixture."""
    operation = operation_at(name)
    doc = make_indexed()
    if not operation.can_run(doc, operation.options).enabled:
        return "cannot run"
    if operation.preview_alpha_transform(operation.options, doc) is not None:
        return "alpha"
    if operation.preview_transform(operation.options, doc) is not None:
        return "colour"
    return "window"


INDEXED_KINDS = {
    name: _indexed_kind(name)
    for name, _label in effect_choices()
    if OPERATION_REGISTRY.is_builtin(name)
}
INDEXED_WINDOW = tuple(name for name, kind in INDEXED_KINDS.items() if kind == "window")
INDEXED_COLOUR = tuple(name for name, kind in INDEXED_KINDS.items() if kind == "colour")

#: Window effects whose nudged values, chosen to move the truecolour fixture,
#: leave the indexed one as it is. The stroke must then leave it alone too.
STILL_ON_INDEXED = {"bevel"}


def test_every_offered_builtin_has_one_of_four_answers_on_an_indexed_image():
    assert set(INDEXED_KINDS.values()) == {"cannot run", "alpha", "colour", "window"}
    assert INDEXED_KINDS["blur"] == "cannot run"
    assert INDEXED_KINDS["set_alpha_max"] == "alpha"
    assert INDEXED_KINDS["invert"] == INDEXED_KINDS["brightness_contrast"] == "colour"
    assert INDEXED_KINDS["median"] == INDEXED_KINDS["clouds"] == "window"
    assert STILL_ON_INDEXED <= set(INDEXED_WINDOW)


@pytest.mark.parametrize("name", INDEXED_WINDOW)
def test_a_whole_canvas_stroke_on_indexed_is_the_operations_own_indices(name):
    """A window effect that runs on an indexed image answers in indices, so
    the oracle holds there unchanged, and the palette is nobody's to touch."""
    operation = operation_at(name)
    reference = make_indexed()
    moved = applied(operation, reference)
    assert moved != (name in STILL_ON_INDEXED)
    np.testing.assert_array_equal(reference.palette.entries, indexed_palette().entries)

    doc = make_indexed()
    palette = doc.palette
    ctx, said = context_for(doc, operation)
    stroke(covering_brush(name), ctx, ZIGZAG)

    assert said == []
    painted = doc.layers[0].pixels
    assert painted.dtype == np.uint8 and painted.ndim == 2
    np.testing.assert_array_equal(painted, reference.layers[0].pixels)
    assert doc.palette is palette
    np.testing.assert_array_equal(palette.entries, indexed_palette().entries)
    assert doc.history.can_undo == moved


def test_a_soft_dab_on_indexed_stipples_between_the_layer_and_the_effect():
    """An index cannot be a blend: under partial coverage each pixel is the
    layer's own or the effect's, with both present across the dab's rim."""
    operation = operation_at("median")
    reference = make_indexed()
    assert applied(operation, reference)
    effect = reference.layers[0].pixels
    before = indexed_noise()

    doc = make_indexed()
    ctx, said = context_for(doc, operation)
    stroke(brush(effect="median", size=61, hardness=0), ctx, ((100, 110),))

    assert said == []
    painted = doc.layers[0].pixels
    differs = effect != before
    took = painted == effect
    kept = painted == before
    assert (took | kept).all()
    rim = differs[80:140, 70:130]
    assert (took[80:140, 70:130] & rim).any() and (kept[80:140, 70:130] & rim).any()
    # Nothing outside the dab moved.
    outside = np.ones_like(differs)
    outside[79:142, 69:132] = False
    np.testing.assert_array_equal(painted[outside], before[outside])


def _targets(operation, doc: Document) -> np.ndarray:
    """What the operation's colour transform makes of each palette entry."""
    transform = operation.preview_transform(operation.options, doc)
    return np.asarray(transform(np.array(doc.palette.entries[:, :3])), dtype=np.int64)


def nearest_same_alpha(palette: Palette, targets: np.ndarray) -> np.ndarray:
    """The table the brush must paint through, worked out the slow way: each
    index goes to the entry of its own alpha nearest its target, and only
    when that entry is strictly nearer than the index's own colour."""
    entries = palette.entries.astype(np.int64)
    lut = np.arange(256, dtype=np.uint8)
    for index, entry in enumerate(entries):
        if entry[3] == 0:
            continue
        best = ((entry[:3] - targets[index]) ** 2).sum()
        for other_index, other in enumerate(entries):
            distance = ((other[:3] - targets[index]) ** 2).sum()
            if other[3] == entry[3] and distance < best:
                best, lut[index] = distance, other_index
    return lut


def assert_same_remap(palette: Palette, targets, before, after, expected) -> None:
    """`after` is `before` through a table as good as `expected`: the same
    indices stay, and each mover lands at the same distance from its target
    within its own alpha. Which of two equal entries wins is not promised."""
    entries = palette.entries.astype(np.int64)
    np.testing.assert_array_equal(after == before, expected[before] == before)
    np.testing.assert_array_equal(entries[after][..., 3], entries[before][..., 3])
    wanted = targets[before]
    np.testing.assert_array_equal(
        ((entries[after][..., :3] - wanted) ** 2).sum(axis=-1),
        ((entries[expected[before]][..., :3] - wanted) ** 2).sum(axis=-1),
    )


@pytest.mark.parametrize("name", INDEXED_COLOUR)
def test_a_colour_effect_on_indexed_moves_each_pixel_to_the_nearest_entry(name):
    """The menu item would edit the palette. The brush leaves it byte for
    byte and moves pixels between its entries instead."""
    operation = operation_at(name)
    doc = make_indexed()
    palette = doc.palette
    before = indexed_noise()
    targets = _targets(operation, doc)
    expected = nearest_same_alpha(palette, targets)

    ctx, said = context_for(doc, operation)
    stroke(covering_brush(name), ctx, ZIGZAG)

    after = doc.layers[0].pixels
    assert doc.palette is palette
    np.testing.assert_array_equal(palette.entries, indexed_palette().entries)
    if (expected == np.arange(256)).all():
        label = effect_brush_module.effect_label(OPERATIONS[name], name)
        assert said == [INDEXED_NO_ENTRY.format(label=label)]
        np.testing.assert_array_equal(after, before)
        assert not doc.history.can_undo
        return
    assert said == []
    assert_same_remap(palette, targets, before, after, expected)
    assert (after[before == TRANSPARENT] == TRANSPARENT).all()
    assert doc.history.undo_description.startswith("Effect Brush (")


def test_brightness_on_indexed_moves_some_indices_and_keeps_the_rest():
    operation = operation_at("brightness_contrast")
    doc = make_indexed()
    before = indexed_noise()
    expected = nearest_same_alpha(doc.palette, _targets(operation, doc))
    used = np.unique(before)
    moving = expected[used] != used
    # The fixture must show both: an entry with a nearer brighter neighbour,
    # and one with none, which the tie rule leaves where it is.
    assert moving.any() and not moving.all()

    ctx, _said = context_for(doc, operation)
    stroke(covering_brush("brightness_contrast"), ctx, ZIGZAG)

    after = doc.layers[0].pixels
    assert (after != before).any()
    np.testing.assert_array_equal(after == before, ~np.isin(before, used[moving]))


def test_an_effect_that_is_identity_in_all_but_name_moves_no_index_on_indexed():
    """Curves at a straight line hands back every colour as it was, and is
    not the identity object the press knows. With duplicate colours in the
    palette, one of them the transparent entry's, an index that lost a tie
    with its twin would move, and one that could reach the transparent entry
    would punch a hole."""
    curves = OPERATIONS["curves"]()
    doc = make_indexed()
    palette = doc.palette
    np.testing.assert_array_equal(_targets(curves, doc), palette.entries[:, :3])

    ctx, said = context_for(doc, curves)
    stroke(covering_brush("curves"), ctx, ZIGZAG)

    assert said == [INDEXED_NO_ENTRY.format(label="Curves")]
    np.testing.assert_array_equal(doc.layers[0].pixels, indexed_noise())
    assert not doc.history.can_undo


@pytest.mark.parametrize("key", ["invert", FIXED_EFFECTS[0].key])
def test_a_colour_effect_on_indexed_paints_inside_a_selection(key):
    """The menu item refuses a selection on an indexed image, since it would
    recolour the whole palette. The brush edits no palette, so it paints, and
    the selection clips it as it clips any stroke. A fixed entry is a colour
    effect like any other there."""
    operation = (
        operation_at(key) if key in OPERATIONS else fixed_operation(FIXED_EFFECTS[0])
    )
    doc = make_indexed()
    doc.selection = Selection.from_rect(Rect(50, 20, 100, 100))
    assert not operation.can_run(doc, operation.options).enabled
    before = indexed_noise()
    free = make_indexed()
    expected = nearest_same_alpha(free.palette, _targets(operation, free))

    ctx, said = context_for(doc, operation)
    stroke(covering_brush(key), ctx, ZIGZAG)

    assert said == []
    after = doc.layers[0].pixels
    inside = np.zeros(before.shape, dtype=bool)
    inside[20:120, 50:150] = True
    np.testing.assert_array_equal(after[~inside], before[~inside])
    assert (after[inside] != before[inside]).any()
    assert_same_remap(
        doc.palette, _targets(operation, free),
        before[20:120, 50:150], after[20:120, 50:150], expected,
    )
    assert doc.selection is not None


def test_an_effect_that_changes_transparency_refuses_an_indexed_image():
    doc = make_indexed()

    _tool, said = _refused(doc, None, "set_alpha_max")

    assert said == [INDEXED_ALPHA_EFFECT.format(label=effect_brush_module.effect_label(
        OPERATIONS["set_alpha_max"], "set_alpha_max"
    ))]
    np.testing.assert_array_equal(doc.layers[0].pixels, indexed_noise())
    assert not doc.history.can_undo


def test_a_selection_refusal_that_stands_without_the_selection_names_that_reason():
    """Match Colours with no source refuses with or without the selection.
    Telling the user to deselect would only send them to the second refusal."""
    operation = OPERATIONS["match_colours"]()
    doc = make_indexed()
    bare_reason = operation.can_run(doc, operation.options).reason
    assert bare_reason
    doc.selection = Selection.from_rect(Rect(50, 20, 100, 100))
    assert operation.can_run(doc, operation.options).reason != bare_reason

    _tool, said = _refused(doc, operation, "match_colours")

    assert said == [bare_reason]


def test_only_a_colour_effect_is_let_past_a_selection_refusal_on_indexed():
    """A window effect that refuses a selection on an indexed image means
    it: asking it without one is no licence to paint."""
    from daubed.core.availability import Availability

    rendered = []

    class Picky(Operation):
        name = "picky_window_probe"
        title = "Picky Probe"
        status_tip = "A probe."
        menu = MENU_EFFECTS

        def availability(self, document):
            if document.selection is not None:
                return Availability(False, "Not inside a selection.")
            return Availability(True)

        def preview_window(self, values, document):
            def render(rect):
                rendered.append(rect)
                return document.active_layer.pixels[rect.slices()] ^ 1

            return render

        def apply(self, document, values):
            return False

    OPERATION_REGISTRY.register(Picky)
    try:
        doc = make_indexed()
        doc.selection = Selection.from_rect(Rect(50, 20, 100, 100))
        _tool, said = _refused(doc, None, Picky.name)
    finally:
        OPERATION_REGISTRY.reset_addons()

    assert said == ["Not inside a selection."]
    assert rendered == []
    np.testing.assert_array_equal(doc.layers[0].pixels, indexed_noise())
