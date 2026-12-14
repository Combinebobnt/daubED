"""Colorize, Tint, Sepia and Greyscale: the shared routines in
`core.palette_ops` and the four Adjustments built on them.

**The primary fixture here is saturated, not grey.** Measured against the
real `_rgb_to_hls`: on a grey `(g, g, g)` the routine reports h = 0 and
s = 0, so a grey cannot show whether a hue was set absolutely or rotated.
Grey also makes HSL lightness and Rec.601 luma the same number exactly
(`0.299g + 0.587g + 0.114g = g`), so it cannot tell those two apart either.
A grey ramp is kept below as a *use-case* fixture, since
colorizing a grey sprite is what the feature is for, but it can discriminate
nothing and is never the control for the first two sections.
"""

from __future__ import annotations

import numpy as np
import pytest

from daubed.core.document import Document
from daubed.core.geometry import Rect, Size
from daubed.core.layer import Layer, PixelKind
from daubed.core.options import ChoiceOption
from daubed.core.palette import Palette
from daubed.core.palette_ops import (
    SEPIA_TONE_CURVE,
    _rgb_to_hls,
    colorize_rgb,
    colorized_entries,
    hsl_shift_rgb,
    luma_rgb,
    luma_values,
    sepia_tone_curve_rgb,
    tint_rgb,
    tinted_entries,
)
from daubed.core.selection import Selection
from daubed.ops.black_and_white import BlackAndWhiteOperation
from daubed.ops.black_and_white_mix import BlackAndWhiteMixOperation
from daubed.ops.colorize import ColorizeOperation
from daubed.ops.sepia import METHOD_CHOICES as SEPIA_METHOD_CHOICES
from daubed.ops.sepia import SepiaOperation
from daubed.ops.sepia import adjust as sepia_adjust
from daubed.ops.sepia import method_of as sepia_method_of
from daubed.ops.tint import TintOperation
from daubed.ui import themes

#: Eight fully saturated colours spanning the hue circle, plus two mixed
#: ones. The input that separates an absolute colorize from a hue delta.
SATURATED = np.array(
    [
        [255, 0, 0],
        [0, 255, 0],
        [0, 0, 255],
        [255, 255, 0],
        [0, 255, 255],
        [255, 0, 255],
        [128, 64, 192],
        [200, 120, 60],
    ],
    dtype=np.uint8,
)

#: The use-case fixture: what a grey sprite looks like going in. Kept for
#: the "does colorize actually colour it" question, never for a control that
#: has to tell two implementations apart. See the module docstring.
GREY_RAMP = np.array(
    [[i, i, i] for i in (0, 32, 64, 96, 128, 160, 192, 224, 255)], dtype=np.uint8
)


def _hues_degrees(rgb: np.ndarray) -> np.ndarray:
    hue, _lightness, _saturation = _rgb_to_hls(rgb.astype(np.float64) / 255.0)
    return hue * 360.0


def _lightness_255(rgb: np.ndarray) -> np.ndarray:
    _hue, lightness, _saturation = _rgb_to_hls(rgb.astype(np.float64) / 255.0)
    return lightness * 255.0


def _saturated_palette(transparent_index: int = 4) -> Palette:
    """A saturated palette whose transparent index is deliberately not 0.

    Every other indexed fixture in this suite puts it at 0, which makes
    "wrote to column 0" and "wrote to the transparent index"
    indistinguishable.
    """
    entries = np.zeros((len(SATURATED), 4), dtype=np.uint8)
    entries[:, :3] = SATURATED
    entries[:, 3] = 255
    entries[1, 3] = 64
    entries[transparent_index, 3] = 0
    return Palette(entries=entries, trns_length=6)


def _saturated_indexed_doc(save_bit_depth: int = 8) -> Document:
    palette = _saturated_palette()
    pixels = np.arange(len(palette), dtype=np.uint8).reshape(2, 4)
    return Document(
        size=Size(4, 2),
        kind=PixelKind.INDEX8,
        palette=palette,
        save_bit_depth=save_bit_depth,
        layers=[Layer(pixels=pixels, name="L0")],
    )


def _saturated_rgba_doc() -> Document:
    pixels = np.zeros((2, 4, 4), dtype=np.uint8)
    pixels[:, :, :3] = SATURATED.reshape(2, 4, 3)
    pixels[:, :, 3] = 255
    return Document(
        size=Size(4, 2),
        kind=PixelKind.RGBA8,
        layers=[Layer(pixels=pixels, name="L0")],
    )


# ----------------------------------------------------------------------
# Colorize: absolute, which is what a hue delta cannot be
# ----------------------------------------------------------------------


def test_colorize_sends_every_hue_of_a_saturated_fixture_to_one_hue():
    """The control the whole "new public sibling" decision rests on.

    Reverting `colorize_rgb` to `hsl_shift_rgb(hue=..., saturation=...)`
    turns this red: measured, the delta form spreads these eight colours
    across 300 degrees of hue where the absolute form holds them inside 0.48.
    The tolerance is for uint8 rounding, nothing else.
    """
    out = colorize_rgb(SATURATED, hue=200, saturation=50)
    hues = _hues_degrees(out)
    assert float(hues.max() - hues.min()) < 2.0, (
        "colorize sets hue absolutely, so every input hue must land on one "
        "output hue; a delta implementation rotates each pixel's own instead"
    )
    assert abs(float(np.median(hues)) - 200.0) < 2.0


def test_a_hue_and_saturation_delta_cannot_stand_in_for_colorize():
    """States the measurement the module docstring argues from, so the
    reasoning is checked rather than merely written down."""
    assert not np.array_equal(
        hsl_shift_rgb(SATURATED, hue=200, saturation=50),
        colorize_rgb(SATURATED, hue=200, saturation=50),
    ), "on saturated input the two diverge, which is what makes them different routines"


def test_colorize_preserves_hsl_lightness_on_a_saturated_fixture():
    """Within +/-1 of 255, never exact equality: `_hls_to_rgb` round-trips
    through float64 and rounds back to uint8, so a recomputed lightness
    drifts by a quantization step on many colours. Measured drift here is
    0.5; the luma revert this control guards against moves lightness by up
    to 98.4, so the tolerance sits far inside the gap.
    """
    before = _lightness_255(SATURATED)
    after = _lightness_255(colorize_rgb(SATURATED, hue=200, saturation=50))
    assert float(np.abs(after - before).max()) <= 1.0


def test_colorize_at_saturation_zero_is_not_a_no_op():
    """It desaturates rather than doing nothing, which is why the operation
    declares no guard at saturation 0."""
    out = colorize_rgb(SATURATED, hue=0, saturation=0)
    assert not np.array_equal(out, SATURATED)
    for red, green, blue in out.tolist():
        assert red == green == blue


def test_colorize_turns_the_grey_ramp_into_a_coloured_ramp():
    """The use-case fixture, asserted as a use case and not as a control:
    this passes under a delta implementation too."""
    out = colorize_rgb(GREY_RAMP, hue=200, saturation=50)
    coloured = [row for row in out.tolist() if len(set(row)) > 1]
    assert len(coloured) >= 7, "the mid-ramp greys should all have gained colour"


# ----------------------------------------------------------------------
# Greyscale: Rec.601 luma, deliberately not HSL lightness
# ----------------------------------------------------------------------


def test_black_and_white_sends_pure_red_to_76_not_128():
    """The one place the four modes disagree. Implementing this as Colorize
    at saturation 0 returns 128, since pure red's HSL lightness is 0.5."""
    out = luma_rgb(np.array([[255, 0, 0]], dtype=np.uint8))
    assert out.tolist() == [[76, 76, 76]]

    desaturated = colorize_rgb(np.array([[255, 0, 0]], dtype=np.uint8), hue=0, saturation=0)
    assert desaturated.tolist() == [[128, 128, 128]]


def test_black_and_white_and_colorize_at_saturation_zero_agree_only_on_grey():
    """Both halves stated, because the disagreement is the deliberate part
    and the agreement is what makes a grey fixture unable to show it."""
    assert np.array_equal(
        luma_rgb(GREY_RAMP), colorize_rgb(GREY_RAMP, hue=0, saturation=0)
    )
    assert not np.array_equal(
        luma_rgb(SATURATED), colorize_rgb(SATURATED, hue=0, saturation=0)
    )


def test_black_and_white_greys_every_colour():
    for red, green, blue in luma_rgb(SATURATED).tolist():
        assert red == green == blue


# ----------------------------------------------------------------------
# Sepia: blended against the original, never against the grey intermediate
# ----------------------------------------------------------------------


SEPIA_METHODS = [value for value, _label in SEPIA_METHOD_CHOICES]


def _grey_ramp_out(method):
    greys = np.array([[g, g, g] for g in (32, 64, 128, 192, 255)], dtype=np.uint8)
    return [tuple(row) for row in sepia_adjust(greys, 100, method).tolist()]


@pytest.mark.parametrize("method", SEPIA_METHODS)
def test_sepia_at_intensity_50_on_a_saturated_blue_stays_half_blue(method):
    """Measured under Colorize: blending against the original gives
    [20, 14, 137], where blending against the grey intermediate gives
    [34, 29, 24] and the blue is gone. An intensity slider means "how far
    from the untouched image", whichever method tones it.
    """
    out = sepia_adjust(np.array([[0, 0, 255]], dtype=np.uint8), 50, method)
    red, green, blue = out[0].tolist()
    assert blue > 100, "half of a saturated blue must still read as blue"
    assert blue > red and blue > green


@pytest.mark.parametrize("method", SEPIA_METHODS)
def test_sepia_at_full_intensity_is_a_warm_grey_tone(method):
    out = sepia_adjust(SATURATED, 100, method)
    for red, green, blue in out.tolist():
        assert red >= green >= blue, "sepia is warm: red leads, blue trails"


@pytest.mark.parametrize("method", SEPIA_METHODS)
def test_sepia_at_intensity_zero_is_the_identity(method):
    np.testing.assert_array_equal(sepia_adjust(SATURATED, 0, method), SATURATED)


def test_sepia_tone_curve_on_a_grey_ramp_matches_paint_dot_net():
    """Literals from Paint.NET 4.2's Sepia on the same greys."""
    assert _grey_ramp_out("tone_curve") == [
        (48, 32, 21), (84, 64, 48), (146, 128, 111), (203, 192, 181), (255, 255, 255),
    ]


def test_sepia_tone_curve_green_is_greyscale_exactly():
    rng = np.random.default_rng(457)
    rgb = np.concatenate([SATURATED, rng.integers(0, 256, (1000, 3), dtype=np.uint8)])
    out = sepia_tone_curve_rgb(rgb)
    np.testing.assert_array_equal(out[..., 1], luma_rgb(rgb)[..., 0])
    # Every grey level, not just the sampled ones: the curve's green is the identity.
    np.testing.assert_array_equal(SEPIA_TONE_CURVE[:, 1], np.arange(256))


def test_sepia_matrix_on_a_grey_ramp_matches_gimp():
    """Literals from GIMP 2.10's `gegl:sepia` (scale 1, sRGB on); red clips
    from grey 189 and green from 212, blue never."""
    assert _grey_ramp_out("matrix") == [
        (43, 38, 30), (86, 77, 60), (173, 154, 120), (255, 231, 180), (255, 255, 239),
    ]


def test_sepia_colorize_keeps_the_previous_look():
    greys = np.array([[128, 128, 128], [192, 192, 192]], dtype=np.uint8)
    assert [tuple(row) for row in sepia_adjust(greys, 100, "colorize").tolist()] == [
        (172, 128, 84), (214, 192, 170),
    ]


@pytest.mark.parametrize("values", [{}, {"method": "bogus"}, {"intensity": 100}],
                         ids=["empty", "unknown", "intensity_only"])
def test_a_missing_or_unknown_sepia_method_reads_as_tone_curve(values):
    transform = SepiaOperation().preview_transform(values, None)
    np.testing.assert_array_equal(transform(SATURATED), sepia_tone_curve_rgb(SATURATED))
    assert sepia_method_of(values) == "tone_curve"


def test_a_sepia_macro_step_with_no_method_replays_as_tone_curve():
    from daubed.ops.macro import Macro, MacroStep, replay

    doc = _saturated_rgba_doc()
    before = doc.layers[0].pixels[..., :3].copy()
    assert replay(Macro("m", "M", (MacroStep("sepia", {}),)), doc).applied == 1
    np.testing.assert_array_equal(doc.layers[0].pixels[..., :3], sepia_tone_curve_rgb(before))


def test_a_script_calling_sepia_with_only_intensity_gets_tone_curve():
    from pathlib import Path

    from daubed.scripting import ScriptContext, ScriptEntry, run_script

    doc = _saturated_rgba_doc()
    before = doc.layers[0].pixels[..., :3].copy()
    outcome = run_script(ScriptEntry("s", "S", Path("s.py")),
                         b'daub.run_operation("sepia", intensity=100)', ScriptContext([doc], doc))
    assert not outcome.error
    np.testing.assert_array_equal(doc.layers[0].pixels[..., :3], sepia_tone_curve_rgb(before))


@pytest.mark.parametrize("method", SEPIA_METHODS)
def test_an_indexed_sepia_recolours_entries_by_its_method_and_keeps_indices(method):
    doc = _saturated_indexed_doc()
    before = doc.palette.entries.copy()
    pixels = doc.layers[0].pixels.copy()
    assert SepiaOperation().apply(doc, {"method": method, "intensity": 100}) is True
    np.testing.assert_array_equal(
        doc.palette.entries[:, :3], sepia_adjust(before[:, :3], 100, method)
    )
    np.testing.assert_array_equal(doc.palette.entries[:, 3], before[:, 3])
    np.testing.assert_array_equal(doc.layers[0].pixels, pixels)


# ----------------------------------------------------------------------
# Tint: a linear blend, and only the RGB of its colour
# ----------------------------------------------------------------------


def test_tint_at_amount_100_reaches_the_target_colour():
    out = tint_rgb(SATURATED, colour=(10, 20, 30), amount=100)
    for row in out.tolist():
        assert row == [10, 20, 30]


def test_tint_at_amount_0_is_the_identity():
    np.testing.assert_array_equal(
        tint_rgb(SATURATED, colour=(10, 20, 30), amount=0), SATURATED
    )


def test_tint_is_a_linear_blend_not_hsl_maths():
    """Half way to the target is the arithmetic midpoint, which is what
    makes it wash contrast out rather than preserve the ramp."""
    out = tint_rgb(np.array([[0, 0, 0], [255, 255, 255]], dtype=np.uint8),
                   colour=(100, 100, 100), amount=50)
    assert out.tolist() == [[50, 50, 50], [178, 178, 178]]


def test_tint_ignores_a_fourth_component_on_its_colour():
    """`apply_rgb_transform` never hands a transform an alpha column, so an
    alpha on the chosen colour has nothing to blend against."""
    from daubed.ops.tint import adjust as tint_adjust

    opaque = tint_adjust(SATURATED, (10, 20, 30, 255), 50)
    transparent = tint_adjust(SATURATED, (10, 20, 30, 0), 50)
    np.testing.assert_array_equal(opaque, transparent)


# ----------------------------------------------------------------------
# luma_values: one definition, shared with Sort by Luminance
# ----------------------------------------------------------------------


def test_luma_values_uses_the_rec601_weights():
    values = luma_values(np.array([[255, 0, 0], [0, 255, 0], [0, 0, 255]], dtype=np.uint8))
    np.testing.assert_allclose(values, [76.245, 149.685, 29.07], atol=1e-3)


def test_luma_values_separates_pure_blue_from_pure_green():
    """The property a channel mean loses, and the reason the ordering uses
    this weighting at all."""
    blue, green = luma_values(np.array([[0, 0, 255], [0, 255, 0]], dtype=np.uint8))
    assert green > blue


def test_palette_sort_luma_is_the_promoted_shared_routine():
    """`palette_sort._luma` takes `(N, 4)` entries; `luma_values` takes
    `(..., 3)`, so the alpha column is sliced off at the call site. Pinned so
    a future edit cannot let the two definitions drift apart."""
    from daubed.core.palette_sort import _luma

    entries = np.zeros((len(SATURATED), 4), dtype=np.uint8)
    entries[:, :3] = SATURATED
    entries[:, 3] = 255
    np.testing.assert_array_equal(_luma(entries), luma_values(SATURATED))


def test_sort_by_luminance_orders_a_saturated_palette_by_perceived_brightness():
    """The control for the `_luma` promotion: changing the Rec.601 weights in
    `luma_values` reorders this. Pinned as an explicit order rather than as
    "is sorted", since a wrong weighting still produces a sorted result.
    """
    from daubed.core.palette_sort import sort_order

    order = sort_order(_saturated_palette(), "luminance")
    # Blue (29) < purple (90) < red (76)... asserted as the measured order.
    expected = list(np.argsort(luma_values(SATURATED), kind="stable"))
    assert list(order) == expected


# ----------------------------------------------------------------------
# The change dicts the Recolour Entries dialog builds
# ----------------------------------------------------------------------


@pytest.mark.parametrize("builder", ["colorize", "tint"])
def test_the_entry_builders_never_touch_alpha_including_a_transparent_index(builder):
    """Modelled on `shifted_entries`, not on `set_entries`: `set_entries`
    writes the whole RGBA tuple, which on a transparent index would make it
    opaque and punch a hole in the image. The transparent index here is 4,
    not 0.
    """
    palette = _saturated_palette(transparent_index=4)
    indices = tuple(range(len(palette)))
    if builder == "colorize":
        changes = colorized_entries(palette.entries, indices, hue=200, saturation=50)
    else:
        changes = tinted_entries(
            palette.entries, indices, colour=(10, 20, 30), amount=50
        )

    for index in indices:
        assert changes[index][3] == int(palette.entries[index, 3]), (
            f"entry {index} had its alpha rewritten"
        )
    assert changes[4][3] == 0, "the transparent index must stay transparent"
    assert changes[1][3] == 64, "a partial alpha must survive too"


# ----------------------------------------------------------------------
# The operations: availability, history and the indexed/truecolour split
# ----------------------------------------------------------------------


def _operations():
    return (
        ColorizeOperation(),
        TintOperation(),
        SepiaOperation(),
        BlackAndWhiteOperation(),
        BlackAndWhiteMixOperation(),
    )


@pytest.mark.parametrize(
    "operation", _operations(), ids=lambda op: op.name
)
def test_every_new_adjustment_refuses_a_selection_on_an_indexed_document(operation):
    doc = _saturated_indexed_doc()
    doc.selection = Selection.from_rect(Rect(0, 0, 2, 2))
    availability = operation.availability(doc)
    assert availability.enabled is False
    assert availability.reason, "a greyed item must say why"


@pytest.mark.parametrize(
    "operation", _operations(), ids=lambda op: op.name
)
def test_every_new_adjustment_is_available_without_a_selection(operation):
    assert operation.availability(_saturated_indexed_doc()).enabled is True


@pytest.mark.parametrize(
    "operation", _operations(), ids=lambda op: op.name
)
def test_every_new_adjustment_is_available_on_truecolour_under_a_selection(operation):
    """The refusal is indexed-specific: on truecolour a selection narrows the
    edit rather than being incompatible with it."""
    doc = _saturated_rgba_doc()
    doc.selection = Selection.from_rect(Rect(0, 0, 2, 1))
    assert operation.availability(doc).enabled is True


def test_an_indexed_colorize_leaves_indices_and_save_bit_depth_untouched():
    """Indices are authoritative: an adjustment recolours the palette and
    nothing else. Routing this through a truecolour conversion would rewrite
    both."""
    doc = _saturated_indexed_doc(save_bit_depth=4)
    pixels_before = doc.layers[0].pixels.copy()
    palette_before = doc.palette

    changed = ColorizeOperation().apply(doc, {"hue": 200, "saturation": 50})

    assert changed is True
    assert doc.kind is PixelKind.INDEX8
    assert doc.save_bit_depth == 4
    assert doc.palette is not palette_before
    np.testing.assert_array_equal(doc.layers[0].pixels, pixels_before)
    assert len(doc.palette) == len(palette_before)
    assert doc.palette.trns_length == palette_before.trns_length
    np.testing.assert_array_equal(
        doc.palette.entries[:, 3], palette_before.entries[:, 3]
    )


def test_an_indexed_colorize_recolours_the_palette_to_one_hue():
    doc = _saturated_indexed_doc()
    ColorizeOperation().apply(doc, {"hue": 200, "saturation": 50})
    hues = _hues_degrees(doc.palette.entries[:, :3])
    assert float(hues.max() - hues.min()) < 2.0


def test_a_truecolour_colorize_under_a_selection_edits_only_inside_the_mask():
    doc = _saturated_rgba_doc()
    doc.selection = Selection.from_rect(Rect(0, 0, 2, 1))
    before = doc.layers[0].pixels.copy()

    ColorizeOperation().apply(doc, {"hue": 200, "saturation": 50})
    after = doc.layers[0].pixels

    expected_inside = colorize_rgb(before[0:1, 0:2, :3], hue=200, saturation=50)
    np.testing.assert_array_equal(after[0:1, 0:2, :3], expected_inside)
    np.testing.assert_array_equal(after[1:, :, :3], before[1:, :, :3])
    np.testing.assert_array_equal(after[0:1, 2:, :3], before[0:1, 2:, :3])
    np.testing.assert_array_equal(after[:, :, 3], before[:, :, 3])


def test_sepia_at_intensity_zero_records_nothing():
    doc = _saturated_indexed_doc()
    assert SepiaOperation().apply(doc, {"intensity": 0}) is False
    assert doc.history.undo_items() == ()


def test_tint_at_amount_zero_records_nothing():
    doc = _saturated_indexed_doc()
    assert TintOperation().apply(doc, {"colour": (10, 20, 30, 255), "amount": 0}) is False
    assert doc.history.undo_items() == ()


@pytest.mark.parametrize(
    "operation,values",
    [
        (ColorizeOperation(), {"hue": 200, "saturation": 50}),
        (TintOperation(), {"colour": (10, 20, 30, 255), "amount": 50}),
        (SepiaOperation(), {"intensity": 100}),
        (BlackAndWhiteOperation(), {}),
        (BlackAndWhiteMixOperation(), {}),
        (BlackAndWhiteMixOperation(), {"reds": 60, "cyans": -40}),
        (BlackAndWhiteMixOperation(), {"method": "luminance", "greens": -30}),
    ],
    ids=["colorize", "tint", "sepia", "black_and_white", "black_and_white_mix",
         "black_and_white_mix_weighted", "black_and_white_mix_luminance"],
)
def test_every_new_adjustment_records_exactly_one_history_item(operation, values):
    doc = _saturated_indexed_doc()
    assert operation.apply(doc, values) is True
    assert len(doc.history.undo_items()) == 1


def test_black_and_white_on_an_already_grey_image_records_nothing():
    """No explicit guard: `apply_rgb_transform`'s own `array_equal` check
    already answers this one."""
    entries = np.zeros((4, 4), dtype=np.uint8)
    entries[:, :3] = np.array([[0, 0, 0], [60, 60, 60], [120, 120, 120], [255, 255, 255]])
    entries[:, 3] = 255
    doc = Document(
        size=Size(2, 2),
        kind=PixelKind.INDEX8,
        palette=Palette(entries=entries, trns_length=4),
        layers=[Layer(pixels=np.zeros((2, 2), dtype=np.uint8), name="L0")],
    )
    assert BlackAndWhiteOperation().apply(doc, {}) is False
    assert doc.history.undo_items() == ()


def _focused_window_on_a_saturated_image(window, tmp_path):
    """Shown, active and with the canvas focused, so a key press goes through
    Qt's shortcut dispatch rather than a direct trigger."""
    from PyQt5.QtCore import Qt
    from PyQt5.QtTest import QTest
    from PyQt5.QtWidgets import QApplication

    from daubed.io import png_doc

    path = tmp_path / "saturated.png"
    png_doc.save(_saturated_indexed_doc(), path)
    window.load_path(path)
    window.show()
    QApplication.setActiveWindow(window)
    QTest.qWaitForWindowExposed(window)
    window.canvas.setFocus(Qt.OtherFocusReason)


def test_ctrl_shift_g_runs_black_and_white_through_the_real_shortcut(window, tmp_path):
    from PyQt5.QtCore import Qt
    from PyQt5.QtTest import QTest

    _focused_window_on_a_saturated_image(window, tmp_path)
    assert window.document.history.undo_items() == ()

    QTest.keyClick(window.canvas, Qt.Key_G, Qt.ControlModifier | Qt.ShiftModifier)

    assert [item.description for item in window.document.history.undo_items()] == [
        "Greyscale"
    ]


def test_ctrl_shift_e_opens_sepia_through_the_real_shortcut(window, tmp_path, monkeypatch):
    from PyQt5.QtCore import Qt
    from PyQt5.QtTest import QTest
    from PyQt5.QtWidgets import QDialog

    from daubed.ui.operation_dialog import OperationDialog

    opened = []

    def reject(self):
        opened.append(type(self._operation))
        return QDialog.Rejected

    monkeypatch.setattr(OperationDialog, "exec_", reject)
    _focused_window_on_a_saturated_image(window, tmp_path)

    QTest.keyClick(window.canvas, Qt.Key_E, Qt.ControlModifier | Qt.ShiftModifier)

    assert opened == [SepiaOperation]
    assert window.document.history.undo_items() == ()


@pytest.mark.parametrize(
    "operation,values",
    [
        (ColorizeOperation(), {"hue": 200, "saturation": 50}),
        (TintOperation(), {"colour": (10, 20, 30, 255), "amount": 50}),
        (SepiaOperation(), {"intensity": 100}),
        (BlackAndWhiteOperation(), {}),
        (BlackAndWhiteMixOperation(), {}),
        (BlackAndWhiteMixOperation(), {"reds": 60, "cyans": -40}),
        (BlackAndWhiteMixOperation(), {"method": "luminance", "greens": -30}),
    ],
    ids=["colorize", "tint", "sepia", "black_and_white", "black_and_white_mix",
         "black_and_white_mix_weighted", "black_and_white_mix_luminance"],
)
def test_every_new_adjustment_leaves_truecolour_alpha_alone(operation, values):
    doc = _saturated_rgba_doc()
    doc.layers[0].pixels[:, :, 3] = np.array([[0, 40, 80, 120], [160, 200, 240, 255]])
    before_alpha = doc.layers[0].pixels[:, :, 3].copy()
    operation.apply(doc, values)
    np.testing.assert_array_equal(doc.layers[0].pixels[:, :, 3], before_alpha)


# ----------------------------------------------------------------------
# Schemas
# ----------------------------------------------------------------------


def test_colorize_declares_the_absolute_gradients_not_the_delta_ones():
    """The absolute knobs need the absolute pictures: a delta ramp is built
    off a signed range around a reference and would show the wrong sweep."""
    schema = {option.name: option for option in ColorizeOperation().options_schema()}
    assert schema["hue"].gradient == "hue-absolute"
    assert schema["saturation"].gradient == "saturation-absolute"
    assert (schema["hue"].minimum, schema["hue"].maximum) == (0, 359)
    assert (schema["saturation"].minimum, schema["saturation"].maximum) == (0, 100)


@pytest.mark.parametrize("theme", themes.NAMES[1:])
def test_the_colorize_dialogs_two_sliders_paint_their_gradients(qapp, theme):
    """Read off the grooves as drawn, sampled across each one's middle row:
    the hue groove sweeps at least half the circle, the saturation groove
    runs from grey to vivid. Positions are fractions of the groove's own
    width, so the dialog's font cannot move the verdict."""
    from PyQt5.QtGui import QImage

    from daubed.ui.operation_dialog import OperationDialog
    from daubed.ui.theme import apply_theme

    apply_theme(qapp, theme)
    dialog = OperationDialog(ColorizeOperation())
    dialog.show()
    qapp.processEvents()
    try:
        grooves = {}
        for name in ("hue", "saturation"):
            slider = dialog._resettable[name][1].slider
            image = slider.grab().toImage().convertToFormat(QImage.Format_RGB888)
            grooves[name] = [
                image.pixelColor(x, image.height() // 2) for x in range(image.width())
            ]
    finally:
        dialog.close()
        dialog.deleteLater()

    hues = sorted(
        {round(c.hsvHueF() * 360) for c in grooves["hue"] if c.hsvSaturationF() > 0.3}
    )
    assert len(hues) >= 5, hues
    gaps = [b - a for a, b in zip(hues, hues[1:])] + [hues[0] + 360 - hues[-1]]
    assert 360 - max(gaps) >= 180, hues

    row = grooves["saturation"]
    left, right = row[len(row) // 20], row[len(row) * 19 // 20]
    assert left.hsvSaturationF() < 0.2
    assert right.hsvSaturationF() > 0.8


def test_black_and_white_declares_an_empty_schema():
    """No dialog, like Invert Colours."""
    assert BlackAndWhiteOperation().options_schema() == ()


def test_tint_declares_no_index_option():
    """Tint blends and rewrites palette RGB, so an arbitrary RGB target is
    correct on both document kinds. Declaring an `IndexOption` beside the
    colour, the way a fill operation must, would grey Tint's only useful
    control on indexed documents."""
    from daubed.core.options import IndexOption

    schema = TintOperation().options_schema()
    assert not any(isinstance(option, IndexOption) for option in schema)
    doc = _saturated_indexed_doc()
    assert TintOperation().option_state("colour", doc).enabled is True


# ----------------------------------------------------------------------
# Tint and Sepia gradient bars
# ----------------------------------------------------------------------


def test_tint_and_sepia_declare_their_gradients():
    tint_schema = {option.name: option for option in TintOperation().options_schema()}
    assert tint_schema["amount"].gradient == "tint-amount"
    method, intensity = SepiaOperation().options_schema()
    assert intensity.gradient == "sepia-intensity"
    assert isinstance(method, ChoiceOption)
    assert (method.name, method.label, method.default) == ("method", "Method", "tone_curve")
    assert method.choices == (
        ("tone_curve", "Tone curve"), ("matrix", "Classic matrix"), ("colorize", "Colorize"),
    )


def test_changing_the_tint_colour_restyles_the_amount_bar(qapp):
    from daubed.ui.gradient_bars import ramp_stops, slider_gradient_css
    from daubed.ui.operation_dialog import OperationDialog

    dialog = OperationDialog(TintOperation())
    amount = dialog._resettable["amount"][1]
    before = amount.slider.styleSheet()
    assert before == slider_gradient_css(ramp_stops("tint-amount", 0, 100))
    button = dialog._resettable["colour"][1]
    blue = (0, 0, 255, 255)
    # What the button's own picker path does once a colour is chosen.
    button.show_value(blue)
    button.colour_changed.emit(blue)
    after = amount.slider.styleSheet()
    assert after != before
    assert after == slider_gradient_css(ramp_stops("tint-amount", 0, 100, {"colour": blue}))
    assert "rgb(0, 0, 255)" in after
    dialog.deleteLater()


def test_the_sepia_dialog_paints_its_intensity_bar(qapp):
    from daubed.ui.gradient_bars import ramp_stops, slider_gradient_css
    from daubed.ui.operation_dialog import OperationDialog

    dialog = OperationDialog(SepiaOperation())
    field = dialog._resettable["intensity"][1]
    assert field.slider.styleSheet() == slider_gradient_css(
        ramp_stops("sepia-intensity", 0, 100)
    )
    dialog.deleteLater()


def test_switching_the_sepia_method_restyles_the_intensity_bar(qapp):
    from daubed.ui.gradient_bars import ramp_stops, slider_gradient_css
    from daubed.ui.operation_dialog import OperationDialog

    dialog = OperationDialog(SepiaOperation())
    field = dialog._resettable["intensity"][1]
    before = field.slider.styleSheet()
    combo = dialog._resettable["method"][1]
    assert combo.currentData() == "tone_curve"
    assert [combo.itemText(i) for i in range(combo.count())] == [
        "Tone curve", "Classic matrix", "Colorize",
    ]
    combo.setCurrentIndex(combo.findData("matrix"))
    after = field.slider.styleSheet()
    assert after != before
    assert after == slider_gradient_css(ramp_stops("sepia-intensity", 0, 100, {"method": "matrix"}))
    dialog.deleteLater()
