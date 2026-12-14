"""Apply Colormap: refusals, both sources, coverage, the landing guard,
selection and layer scope, undo, preview parity and macro round trips.

The fixtures put the transparent index at 5, not 0, so a blank layer of
zeros is opaque here and "paints index 0 over everything" cannot pass by
accident.
"""

import json

import numpy as np
import pytest

from daubed.core.document import Document
from daubed.core.geometry import Rect, Size
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.core.palette_view import computed_light_table
from daubed.core.preview import LayersPreview, WindowPreview, preview_for
from daubed.core.selection import Selection
from daubed.ops.apply_colormap import (
    COMPUTED_ROW_REFUSAL,
    NEEDS_INDEXED,
    ApplyColormapOperation,
    landing_pixels,
)
from daubed.ops.macro import Macro, MacroStep, replay
from daubed.ops.over_layers import apply_over_layers

TRANSPARENT = 5


def grey_palette(*, reverse: bool = False, transparent: int = TRANSPARENT) -> Palette:
    """Entry i is grey i (or 255 - i), opaque except `transparent`."""
    entries = np.zeros((256, 4), dtype=np.uint8)
    levels = np.arange(256)[::-1] if reverse else np.arange(256)
    entries[:, :3] = levels[:, None]
    entries[:, 3] = 255
    entries[transparent, 3] = 0
    return Palette(entries)


def doc(*layers, palette=None, active=0) -> Document:
    if not layers:
        layers = (np.array([[5, 10, 40, 200], [255, 5, 128, 0]], dtype=np.uint8),)
    palette = grey_palette() if palette is None else palette
    h, w = np.asarray(layers[0]).shape
    return Document(
        size=Size(w, h), kind=PixelKind.INDEX8, palette=palette, active_index=active,
        layers=[
            Layer(np.array(p, dtype=np.uint8), name=f"Layer {i}") for i, p in enumerate(layers)
        ],
    )


def remap_sending(**moves) -> tuple[int, ...]:
    table = list(range(256))
    for source, target in moves.items():
        table[int(source.removeprefix("i"))] = target
    return tuple(table)


def loaded(remap, **extra) -> dict:
    return {"source": "loaded", "remap": remap, **extra}


# Refusals


def test_truecolour_is_refused_with_the_decided_text():
    rgba = Document(
        size=Size(1, 1), kind=PixelKind.RGBA8,
        layers=[Layer(np.zeros((1, 1, 4), dtype=np.uint8))],
    )
    op = ApplyColormapOperation()
    assert op.can_open(rgba).reason == NEEDS_INDEXED
    assert op.can_run(rgba, {}).reason == NEEDS_INDEXED
    assert NEEDS_INDEXED == (
        "Apply Colormap remaps palette indices. Convert the image to indexed first."
    )
    assert not op.apply(rgba, {})


def test_a_short_palette_is_refused_and_says_why():
    short = Palette(np.array([[i, i, i, 255] for i in range(16)], dtype=np.uint8))
    document = doc(np.zeros((2, 2), dtype=np.uint8), palette=short)
    reason = ApplyColormapOperation().can_open(document).reason
    assert "256-colour palette" in reason and "has 16" in reason
    assert "past a short palette's end have no colour" in reason


def test_a_computed_row_past_31_is_refused_but_a_loaded_one_is_not():
    op = ApplyColormapOperation()
    document = doc()
    assert op.can_open(document).enabled
    refused = op.can_run(document, {"source": "computed", "row": 32})
    assert not refused.enabled and refused.reason == COMPUTED_ROW_REFUSAL
    assert op.can_run(document, {"source": "computed", "row": 31}).enabled
    assert op.can_run(document, loaded(tuple(range(256)), row=32)).enabled
    assert preview_for(op, {"source": "computed", "row": 32}, document) is None


def test_a_malformed_remap_refuses_rather_than_repairs():
    op = ApplyColormapOperation()
    reason = op.can_run(doc(), loaded((1, 2, 3))).reason
    assert reason and "256" in reason


# Both sources


def test_computed_applies_that_palettes_own_row_and_keeps_coverage():
    document = doc()
    before = document.layers[0].pixels.copy()
    values = {"source": "computed", "row": 20, "fade": (0, 0, 0, 255)}
    assert ApplyColormapOperation().apply(document, values)
    row = computed_light_table(document.palette, (0, 0, 0))[20]
    after = document.layers[0].pixels
    opaque = before != TRANSPARENT
    np.testing.assert_array_equal(after[opaque], row[before[opaque]])
    # Coverage: the transparent index stays where it was, whatever row 20 says.
    assert row[TRANSPARENT] != TRANSPARENT
    np.testing.assert_array_equal(after[~opaque], TRANSPARENT)


def test_loaded_applies_the_remap_alone_and_ignores_row_and_fade():
    remap = remap_sending(i10=11, i40=41, i200=201)
    document = doc()
    values = loaded(remap, row=31, fade=(255, 0, 0, 255))
    assert ApplyColormapOperation().apply(document, values)
    np.testing.assert_array_equal(
        document.layers[0].pixels, [[5, 11, 41, 201], [255, 5, 128, 0]],
    )


def test_a_row_sending_the_transparent_index_elsewhere_leaves_holes_alone():
    document = doc()
    assert not ApplyColormapOperation().apply(document, loaded(remap_sending(i5=200)))
    assert document.layers[0].pixels[0, 0] == TRANSPARENT
    assert not document.history.undo_items()


# The landing guard


@pytest.mark.parametrize("policy, landed_on", [("nearest", 4), ("leave", 10)])
def test_an_opaque_entry_sent_onto_the_transparent_index_is_guarded(policy, landed_on):
    """Grey 5 is the transparent entry, so its nearest opaque grey is 4 (6
    ties, and the first minimum wins)."""
    document = doc()
    values = loaded(remap_sending(i10=TRANSPARENT, i40=41), onto_transparent=policy)
    assert landing_pixels(document, values) == 1
    assert ApplyColormapOperation().apply(document, values)
    pixels = document.layers[0].pixels
    assert pixels[0, 1] == landed_on
    assert pixels[0, 2] == 41
    assert np.count_nonzero(pixels == TRANSPARENT) == 2


def test_the_run_report_counts_before_the_run_and_names_the_policy():
    op = ApplyColormapOperation()
    document = doc()
    values = loaded(remap_sending(i10=TRANSPARENT, i255=TRANSPARENT))
    assert op.run_report(document, values) == (
        "2 pixels would have changed transparency and took the nearest same-alpha colour."
    )
    leave = {**values, "onto_transparent": "leave"}
    assert op.run_report(document, leave) == (
        "2 pixels would have changed transparency and were left unchanged."
    )
    assert op.run_report(document, loaded(tuple(range(256)))) == (
        "No pixel changed its transparency."
    )
    assert op.run_report(document, {"source": "computed", "row": 40}) == ""


# Scope: selection, layers, undo, preview


def test_a_hard_selection_limits_the_write_and_the_count():
    document = doc()
    mask = np.array([[False, True, True, False], [False, False, True, False]])
    document.selection = Selection.from_mask(Rect(0, 0, 4, 2), mask)
    values = loaded(remap_sending(
        i10=TRANSPARENT, i255=TRANSPARENT, i40=41, i128=129, i200=201,
    ))
    # The 10 is selected and lands; the 255 lands too but is not selected.
    assert landing_pixels(document, values) == 1
    assert ApplyColormapOperation().apply(document, values)
    np.testing.assert_array_equal(
        document.layers[0].pixels, [[5, 4, 41, 200], [255, 5, 129, 0]],
    )


def test_only_the_active_layer_changes_in_one_undo_step():
    other = np.full((2, 4), 40, dtype=np.uint8)
    document = doc(other, np.full((2, 4), 40, dtype=np.uint8), active=1)
    values = loaded(remap_sending(i40=41))
    assert ApplyColormapOperation().apply(document, values)
    np.testing.assert_array_equal(document.layers[0].pixels, other)
    np.testing.assert_array_equal(document.layers[1].pixels, 41)
    assert [item.description for item in document.history.undo_items()] == ["Apply Colormap"]
    assert document.history.undo(document)
    np.testing.assert_array_equal(document.layers[1].pixels, 40)
    assert not document.history.undo_items()


def test_selected_layers_run_once_each_folded_into_one_step_and_counted_together():
    layers = [np.full((2, 3), 10, dtype=np.uint8), np.full((2, 3), 40, dtype=np.uint8),
              np.full((2, 3), 10, dtype=np.uint8)]
    document = doc(*layers, active=2)
    op = ApplyColormapOperation()
    values = loaded(remap_sending(i10=TRANSPARENT), onto_transparent="leave")
    assert landing_pixels(document, values, layers=[2, 0]) == 12
    values = loaded(remap_sending(i10=11, i40=TRANSPARENT))
    assert landing_pixels(document, values, layers=[2, 0]) == 0
    outcome = apply_over_layers(op, document, [2, 0], values, describe=lambda n: f"AC ({n})")
    assert outcome.changed == 2
    assert [item.description for item in document.history.undo_items()] == ["AC (2)"]
    np.testing.assert_array_equal(document.layers[0].pixels, 11)
    np.testing.assert_array_equal(document.layers[1].pixels, 40)
    np.testing.assert_array_equal(document.layers[2].pixels, 11)


def test_the_preview_is_the_applied_result_at_every_step():
    rng = np.random.default_rng(388)
    pixels = rng.integers(0, 256, (9, 11), dtype=np.uint8)
    pixels[2:5, 3:7] = TRANSPARENT
    document = doc(pixels)
    values = {"source": "computed", "row": 24, "fade": (90, 10, 10, 255)}
    op = ApplyColormapOperation()
    spec = preview_for(op, values, document)
    assert isinstance(spec, WindowPreview) and spec.pointwise
    shown = spec.render(document.rect)
    np.testing.assert_array_equal(spec.render(Rect(1, 2, 9, 6), step=2), shown[2:8:2, 1:10:2])
    assert op.apply(document, values)
    np.testing.assert_array_equal(document.layers[0].pixels, shown)


def test_a_multi_layer_preview_covers_every_selected_layer():
    document = doc(np.full((2, 2), 10, np.uint8), np.full((2, 2), 40, np.uint8), active=1)
    spec = preview_for(ApplyColormapOperation(), loaded(remap_sending(i10=11, i40=41)),
                       document, layers=[1, 0])
    assert isinstance(spec, LayersPreview)
    renders = {part.layer_uid: part.render(document.rect) for part in spec.parts}
    by_layer = [renders[layer.uid] for layer in document.layers]
    np.testing.assert_array_equal(by_layer[0], 11)
    np.testing.assert_array_equal(by_layer[1], 41)


# Macros


def _round_trip(values) -> Macro:
    macro = Macro(name="bake", title="Bake", steps=(MacroStep("apply_colormap", values),))
    return Macro.from_json_ready(json.loads(json.dumps(macro.to_json_ready())), "bake")


def test_a_loaded_step_survives_a_file_round_trip_and_replays_its_table():
    remap = remap_sending(i10=TRANSPARENT, i40=41, i200=3)
    values = {**loaded(list(remap)), "row": 7}
    expected = doc()
    ApplyColormapOperation().apply(expected, values)
    target = doc()
    outcome = replay(_round_trip(values), target)
    assert outcome.applied == 1 and outcome.refused_at is None
    np.testing.assert_array_equal(target.layers[0].pixels, expected.layers[0].pixels)
    assert len(target.history.undo_items()) == 1


def test_a_computed_step_replayed_on_another_palette_bakes_that_palettes_table():
    values = {"source": "computed", "row": 12, "fade": [0, 0, 0, 255]}
    first = doc()
    second = doc(palette=grey_palette(reverse=True))
    tables = [computed_light_table(d.palette, (0, 0, 0))[12] for d in (first, second)]
    assert not np.array_equal(tables[0], tables[1])
    macro = _round_trip(values)
    for document, table in zip((first, second), tables):
        before = document.layers[0].pixels.copy()
        assert replay(macro, document).applied == 1
        opaque = before != TRANSPARENT
        np.testing.assert_array_equal(document.layers[0].pixels[opaque], table[before[opaque]])


def test_a_step_with_a_computed_row_past_31_is_refused_before_anything_runs():
    target = doc()
    outcome = replay(_round_trip({"source": "computed", "row": 33}), target)
    assert outcome.refused_at == 0 and COMPUTED_ROW_REFUSAL in outcome.reason
    assert not target.history.undo_items()


def test_an_effect_brush_stroke_over_the_whole_canvas_is_the_operations_own_result():
    """Brushable: a table lookup per pixel, cheap at any size. The brush's
    oracle fixture has a 32-colour palette this operation refuses, so it is
    checked here over a full one."""
    from tests.test_effect_brush import SIZE, ZIGZAG, context_for, covering_brush, stroke

    rng = np.random.default_rng(76)
    pixels = rng.integers(0, 256, (SIZE.h, SIZE.w), dtype=np.uint8)
    pixels[40:60, :] = TRANSPARENT
    op = ApplyColormapOperation()
    op.set_option("row", 18)
    op.set_option("fade", (30, 60, 200, 255))
    reference = doc(pixels)
    assert op.apply(reference, op.options)

    document = doc(pixels.copy())
    palette = document.palette
    ctx, said = context_for(document, op)
    stroke(covering_brush("apply_colormap"), ctx, ZIGZAG)
    assert said == []
    np.testing.assert_array_equal(document.layers[0].pixels, reference.layers[0].pixels)
    assert document.palette is palette
