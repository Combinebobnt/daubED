"""Apply Translation: refusals, each engine's table, coverage, the landing
guard, palettes shorter than 256, selection and layer scope, undo, preview
parity and macro round trips.

The fixtures put the transparent index at 5 (or 3 on the short palette),
not 0, so a blank layer of zeros is opaque here and "paints index 0 over
everything" cannot pass by accident.
"""

import json

import numpy as np
import pytest

from daubed.core.document import Document
from daubed.core.geometry import Rect, Size
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.core.preview import WindowPreview, preview_for
from daubed.core.selection import Selection
from daubed.core.translation import translation_table
from daubed.ops.apply_translation import (
    NEEDS_INDEXED,
    ApplyTranslationOperation,
    landing_pixels,
)
from daubed.ops.macro import Macro, MacroStep, describe_steps, replay
from daubed.ops.over_layers import apply_over_layers
from tests.test_apply_colormap import TRANSPARENT, doc

#: Zandronum has no `#` clause; UZDoom has.
COLOURISE = "112:127=#[1,2,3]"
ZANDRONUM_REFUSAL = (
    "Clause 1 (112:127=#[1,2,3]): Zandronum's DECORATE parser has no # or @ clause; "
    "choose UZDoom for these"
)


def short_palette(transparent: int = 3) -> Palette:
    """Twelve entries, grey 20*i, opaque except `transparent`."""
    entries = np.zeros((12, 4), dtype=np.uint8)
    entries[:, :3] = (np.arange(12) * 20)[:, None]
    entries[:, 3] = 255
    entries[transparent, 3] = 0
    return Palette(entries)


def run(document, text, **extra) -> bool:
    return ApplyTranslationOperation().apply(document, {"translation": text, **extra})


# Refusals


def test_truecolour_is_refused_with_the_decided_text():
    rgba = Document(
        size=Size(1, 1), kind=PixelKind.RGBA8,
        layers=[Layer(np.zeros((1, 1, 4), dtype=np.uint8))],
    )
    op = ApplyTranslationOperation()
    assert NEEDS_INDEXED == (
        "Apply Translation remaps palette indices. Convert the image to indexed first."
    )
    assert op.can_open(rgba).reason == NEEDS_INDEXED
    assert op.can_run(rgba, {"translation": "1:2=3:4"}).reason == NEEDS_INDEXED
    assert not op.apply(rgba, {"translation": "1:2=3:4"})


def test_empty_text_opens_but_refuses_to_run_with_its_reason():
    op = ApplyTranslationOperation()
    document = doc()
    assert op.can_open(document).enabled
    reason = op.can_run(document, {"translation": "  "}).reason
    assert reason == "The translation: type at least one clause, such as 112:127=96:111"
    assert op.can_run(document, {}).reason == reason
    assert preview_for(op, {}, document) is None
    assert not op.apply(document, {})


def test_a_parse_error_refuses_with_the_clause_named():
    op = ApplyTranslationOperation()
    document = doc()
    assert op.can_run(document, {"translation": COLOURISE}).reason == ZANDRONUM_REFUSAL
    assert op.can_run(document, {"translation": COLOURISE, "engine": "uzdoom"}).enabled
    reason = op.can_run(document, {"translation": '"1:2=3:4", "5:6=oops"'}).reason
    assert reason.startswith("Clause 2 (5:6=oops): ")


def test_over_long_text_is_refused_not_cut():
    values = {"translation": "1:2=3:4" + " " * 4100}
    reason = ApplyTranslationOperation().can_run(doc(), values).reason
    assert reason == (
        "The translation cannot be used: it is 4107 characters; at most 4096 are allowed."
    )


# Tables, coverage and the guard


@pytest.mark.parametrize("engine, middle", [("uzdoom", 1), ("zandronum", 0)])
def test_each_engine_rounds_an_index_range_its_own_way(engine, middle):
    pixels = np.array([[0, 1, 2]], dtype=np.uint8)
    document = doc(pixels)
    assert run(document, "0:2=0:1", engine=engine)
    np.testing.assert_array_equal(document.layers[0].pixels, [[0, middle, 1]])


def test_a_clause_sending_the_transparent_index_elsewhere_leaves_holes_alone():
    pixels = np.array([[5, 10, 5, 4]], dtype=np.uint8)
    document = doc(pixels)
    assert run(document, '"5:5=200:200", "10:10=11:11"')
    np.testing.assert_array_equal(document.layers[0].pixels, [[5, 11, 5, 4]])


@pytest.mark.parametrize("policy, landed_on", [("nearest", 4), ("leave", 10)])
def test_an_opaque_entry_sent_onto_the_transparent_index_is_guarded(policy, landed_on):
    document = doc(np.array([[10, 40, 5]], dtype=np.uint8))
    values = {"translation": "10:10=5:5", "onto_transparent": policy}
    assert landing_pixels(document, values) == 1
    # Leave unchanged changes nothing here, so it records nothing either.
    assert ApplyTranslationOperation().apply(document, values) is (policy == "nearest")
    np.testing.assert_array_equal(document.layers[0].pixels, [[landed_on, 40, 5]])


def test_the_run_report_counts_before_the_run_and_names_the_policy():
    document = doc(np.array([[10, 10, 40]], dtype=np.uint8))
    op = ApplyTranslationOperation()
    values = {"translation": "10:10=5:5", "onto_transparent": "leave"}
    assert op.run_report(document, values) == (
        "2 pixels would have changed transparency and were left unchanged."
    )
    assert op.run_report(document, {"translation": "40:40=41:41"}) == (
        "No pixel changed its transparency."
    )
    assert op.run_report(document, {"translation": "oops"}) == ""


# Short palettes


def test_a_translation_applies_on_a_palette_shorter_than_256():
    palette = short_palette()
    pixels = np.array([[0, 1, 2, 3], [9, 10, 11, 200]], dtype=np.uint8)
    document = doc(pixels, palette=palette)
    op = ApplyTranslationOperation()
    text = '"0:2=11:9", "9:11=[255,255,255]:[0,0,0]"'
    assert op.can_run(document, {"translation": text}).enabled
    assert op.apply(document, {"translation": text})
    # 3 is transparent and 200 is past the end: both keep their index. Colour
    # matching skips index 0 as both engines' matcher does, so black is 1.
    np.testing.assert_array_equal(document.layers[0].pixels, [[11, 10, 9, 3], [11, 6, 1, 200]])
    np.testing.assert_array_equal(
        translation_table(text, palette, "zandronum")[[0, 1, 2, 9, 10, 11]],
        [11, 10, 9, 11, 6, 1],
    )


def test_an_index_past_a_short_palettes_end_is_a_parse_error_naming_the_clause():
    document = doc(palette=short_palette())
    reason = ApplyTranslationOperation().can_run(
        document, {"translation": '"0:1=2:3", "4:5=10:12"'},
    ).reason
    assert reason == (
        "Clause 2 (4:5=10:12): target index 12 is outside this palette's 0 to 11"
    )


# Scope and undo


def test_a_hard_selection_limits_the_write_and_the_count():
    document = doc()  # [[5, 10, 40, 200], [255, 5, 128, 0]]
    mask = np.array([[False, True, True, False], [False, False, True, False]])
    document.selection = Selection.from_mask(Rect(0, 0, 4, 2), mask)
    values = {"translation": '"10:10=5:5", "255:255=5:5", "40:40=41:41", "128:128=129:129"'}
    assert landing_pixels(document, values) == 1
    assert ApplyTranslationOperation().apply(document, values)
    np.testing.assert_array_equal(
        document.layers[0].pixels, [[5, 4, 41, 200], [255, 5, 129, 0]],
    )


def test_only_the_active_layer_changes_in_one_undo_step():
    other = np.full((2, 4), 40, dtype=np.uint8)
    document = doc(other, np.full((2, 4), 40, dtype=np.uint8), active=1)
    assert run(document, "40:40=41:41")
    np.testing.assert_array_equal(document.layers[0].pixels, other)
    np.testing.assert_array_equal(document.layers[1].pixels, 41)
    assert [item.description for item in document.history.undo_items()] == ["Apply Translation"]
    assert document.history.undo(document)
    np.testing.assert_array_equal(document.layers[1].pixels, 40)
    assert not document.history.undo_items()


def test_selected_layers_run_once_each_folded_into_one_step_and_counted_together():
    layers = [np.full((2, 3), 10, dtype=np.uint8), np.full((2, 3), 40, dtype=np.uint8),
              np.full((2, 3), 10, dtype=np.uint8)]
    document = doc(*layers, active=2)
    op = ApplyTranslationOperation()
    assert landing_pixels(document, {"translation": "10:10=5:5"}, layers=[2, 0]) == 12
    values = {"translation": '"10:10=11:11", "40:40=5:5"'}
    assert landing_pixels(document, values, layers=[2, 0]) == 0
    outcome = apply_over_layers(op, document, [2, 0], values, describe=lambda n: f"AT ({n})")
    assert outcome.changed == 2
    assert [item.description for item in document.history.undo_items()] == ["AT (2)"]
    np.testing.assert_array_equal(document.layers[0].pixels, 11)
    np.testing.assert_array_equal(document.layers[1].pixels, 40)
    np.testing.assert_array_equal(document.layers[2].pixels, 11)


def test_the_preview_is_the_applied_result_at_every_step():
    rng = np.random.default_rng(388)
    pixels = rng.integers(0, 256, (9, 11), dtype=np.uint8)
    pixels[2:5, 3:7] = TRANSPARENT
    document = doc(pixels)
    values = {"translation": '"0:127=127:0", "128:255=[255,0,0]:[0,0,64]"', "engine": "uzdoom"}
    op = ApplyTranslationOperation()
    spec = preview_for(op, values, document)
    assert isinstance(spec, WindowPreview) and spec.pointwise
    shown = spec.render(document.rect)
    np.testing.assert_array_equal(spec.render(Rect(1, 2, 9, 6), step=2), shown[2:8:2, 1:10:2])
    assert op.apply(document, values)
    np.testing.assert_array_equal(document.layers[0].pixels, shown)


# Macros


def _round_trip(values) -> Macro:
    macro = Macro(name="tr", title="Tr", steps=(MacroStep("apply_translation", values),))
    return Macro.from_json_ready(json.loads(json.dumps(macro.to_json_ready())), "tr")


def test_a_step_survives_a_file_round_trip_and_replays_its_table():
    values = {
        "translation": '"10:10=5:5", "40:40=41:41", "200:255=0:1"', "engine": "uzdoom",
        "onto_transparent": "leave",
    }
    expected = doc()
    assert ApplyTranslationOperation().apply(expected, values)
    macro = _round_trip(values)
    assert macro.steps[0].values == values
    assert describe_steps(macro) == [
        'Step 1 (Apply Translation): Translation "10:10=5:5", ..., Engine UZDoom, '
        "Onto transparent Leave unchanged"
    ]
    target = doc()
    outcome = replay(macro, target)
    assert outcome.applied == 1 and outcome.refused_at is None
    np.testing.assert_array_equal(target.layers[0].pixels, expected.layers[0].pixels)
    assert len(target.history.undo_items()) == 1


def test_a_step_replayed_on_another_palette_builds_that_palettes_table():
    values = {"translation": "0:11=[0,0,0]:[255,255,255]"}
    full, short = doc(np.arange(12, dtype=np.uint8)[None, :]), doc(
        np.arange(12, dtype=np.uint8)[None, :], palette=short_palette(),
    )
    macro = _round_trip(values)
    for document in (full, short):
        assert replay(macro, document).applied == 1
    assert not np.array_equal(full.layers[0].pixels, short.layers[0].pixels)
    expected = translation_table(values["translation"], short.palette)[np.arange(12)]
    expected[3] = 3  # The short palette's transparent entry keeps its index.
    np.testing.assert_array_equal(short.layers[0].pixels[0], expected)


def test_a_step_that_does_not_parse_is_refused_before_anything_runs():
    target = doc()
    outcome = replay(_round_trip({"translation": COLOURISE}), target)
    assert outcome.refused_at == 0 and ZANDRONUM_REFUSAL in outcome.reason
    assert not target.history.undo_items()


def test_an_effect_brush_stroke_over_the_whole_canvas_is_the_operations_own_result():
    """Brushable: a table lookup per pixel, cheap at any size. The brush's
    oracle fixture is truecolour, which this operation refuses, so it is
    checked here over an indexed one."""
    from tests.test_effect_brush import SIZE, ZIGZAG, context_for, covering_brush, stroke

    rng = np.random.default_rng(77)
    pixels = rng.integers(0, 256, (SIZE.h, SIZE.w), dtype=np.uint8)
    pixels[40:60, :] = TRANSPARENT
    op = ApplyTranslationOperation()
    op.set_option("translation", '"0:127=127:0", "200:255=[255,0,0]:[0,0,255]"')
    reference = doc(pixels)
    assert op.apply(reference, op.options)

    document = doc(pixels.copy())
    palette = document.palette
    ctx, said = context_for(document, op)
    stroke(covering_brush("apply_translation"), ctx, ZIGZAG)
    assert said == []
    np.testing.assert_array_equal(document.layers[0].pixels, reference.layers[0].pixels)
    assert document.palette is palette


def test_an_effect_brush_press_at_the_empty_default_refuses_with_the_reason():
    """The default text does not parse, so a press says what to type and
    leaves the layer and history alone."""
    from tests.test_effect_brush import SIZE, ZIGZAG, context_for, covering_brush, stroke

    pixels = np.random.default_rng(1).integers(0, 256, (SIZE.h, SIZE.w), dtype=np.uint8)
    document = doc(pixels.copy())
    ctx, said = context_for(document, ApplyTranslationOperation())
    stroke(covering_brush("apply_translation"), ctx, ZIGZAG)
    assert said == ["The translation: type at least one clause, such as 112:127=96:111"]
    np.testing.assert_array_equal(document.layers[0].pixels, pixels)
    assert not document.history.undo_items()
