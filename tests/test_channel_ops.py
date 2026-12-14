"""Literal byte contracts for RGB mixing and alpha edits."""

from __future__ import annotations

import numpy as np
import pytest

from daubed.core.document import Document
from daubed.core.geometry import Rect, Size
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.core.progress import NULL_PROGRESS, CancelAfter, Cancelled, CancelToken, cancel_scope
from daubed.core.selection import Selection
from daubed.ops import channel_mixer
from daubed.ops.channel_mixer import ChannelMixerOperation
from daubed.ops.kernel import EdgeBehaviour, apply_kernel, kernel_preview
from daubed.ops.luma_alpha import LumaAlphaOperation, alpha_from_layer_kernel
from daubed.ops.macro import Macro, MacroStep, replay


def _rgba(pixels, *other_layers):
    pixels = np.array(pixels, dtype=np.uint8, copy=True)
    h, w = pixels.shape[:2]
    return Document(size=Size(w, h), kind=PixelKind.RGBA8,
                    layers=[Layer(pixels=pixels, name="Target"), *other_layers], active_index=0)


def _indexed():
    entries = np.array([[10, 40, 90, 255], [20, 77, 12, 64], [10, 40, 90, 0],
                        [90, 52, 11, 255], [71, 53, 31, 255]], dtype=np.uint8)
    return Document(
        size=Size(3, 1), kind=PixelKind.INDEX8, palette=Palette(entries, trns_length=4),
        layers=[Layer(pixels=np.array([[0, 2, 0]], dtype=np.uint8), name="Target", locked=True),
                Layer(pixels=np.array([[1, 2, 3]], dtype=np.uint8), name="Hidden", visible=False)],
        active_index=0,
    )


@pytest.mark.parametrize(("values", "expected"), [
    ({"mode": "swap"}, (90, 40, 10)),
    ({"mode": "copy"}, (10, 40, 10)),
    ({"mode": "extract", "source": "green"}, (40, 40, 40)),
    ({"mode": "invert", "source": "blue"}, (10, 40, 165)),
])
def test_mixer_quick_modes_ignore_both_mix_rows_and_luminosity(values, expected):
    doc = _rgba([[(10, 40, 90, 0), (10, 40, 90, 64)]])
    values = {**values, "monochrome": True, "preserve_luminosity": True,
              "grey_constant": 100, "red_constant": 200}
    op = ChannelMixerOperation()
    preview = op.preview_transform(values, doc)
    np.testing.assert_array_equal(preview(doc.active_layer.pixels[..., :3]), [[expected, expected]])
    assert op.apply(doc, values)
    np.testing.assert_array_equal(doc.active_layer.pixels, [[(*expected, 0), (*expected, 64)]])


def test_mixer_matrix_rb_swap_reads_the_original_triple_in_each_row():
    doc = _rgba([[(10, 40, 90, 67)]])
    assert ChannelMixerOperation().apply(doc, {
        "red_red": 0, "red_blue": 100, "blue_blue": 0, "blue_red": 100,
    })
    assert tuple(doc.active_layer.pixels[0, 0]) == (90, 40, 10, 67)


@pytest.mark.parametrize(("pixel", "values", "expected"), [
    ((0, 0, 0), {"red_constant": 50}, (128, 0, 0)),
    ((10, 40, 90), {"red_red": -50, "red_green": 125, "green_constant": 50,
                    "blue_green": 200, "blue_blue": 200}, (45, 168, 255)),
    ((255, 255, 255), {"red_red": -200, "red_green": -200, "red_blue": -200,
                       "red_constant": -200, "green_red": 200, "green_green": 200,
                       "green_blue": 200, "green_constant": 200}, (0, 255, 255)),
    ((10, 40, 90), {"monochrome": True}, (37, 37, 37)),
    ((10, 40, 90), {"monochrome": True, "grey_red": -100, "grey_green": 0,
                    "grey_blue": 50, "grey_constant": 25, "red_constant": 200,
                    "preserve_luminosity": True}, (99, 99, 99)),
    ((10, 40, 90), {"preserve_luminosity": True, "red_red": 0, "green_green": 0,
                    "blue_blue": 0}, (37, 37, 37)),
    ((10, 40, 90), {"preserve_luminosity": True, "green_green": 0,
                    "blue_blue": 0}, (123, 0, 0)),
    # Blue alone cannot reach luma 200, so it pales toward grey rather than clamping.
    ((200, 200, 200), {"preserve_luminosity": True, "red_red": 0,
                       "green_green": 0}, (193, 193, 255)),
])
def test_mixer_literal_mix_rows_and_luminosity(pixel, values, expected):
    doc = _rgba([[(*pixel, 1)]])
    assert ChannelMixerOperation().apply(doc, values)
    assert tuple(doc.active_layer.pixels[0, 0]) == (*expected, 1)


@pytest.mark.parametrize("values", [{}, {"preserve_luminosity": True, "red_red": 50,
                                       "green_green": 50, "blue_blue": 50},
                                    {"mode": "swap", "destination": "red"},
                                    {"mode": "copy", "destination": "red"}])
def test_mixer_identity_neutral_rescale_and_same_channel_are_unrecorded(values):
    doc = _rgba([[(128, 128, 128, 64)]])
    assert not ChannelMixerOperation().apply(doc, values)
    assert not doc.history.undo_items()
    assert tuple(doc.active_layer.pixels[0, 0]) == (128, 128, 128, 64)


def test_mixer_strided_chunks_pair_original_luma_and_poll_cancellation(monkeypatch):
    monkeypatch.setattr(channel_mixer, "_MIX_CHUNK", 4)
    # Both spatial axes are strided, as can happen in a sampled preview.
    rgba = np.zeros((4, 14, 4), dtype=np.uint8)
    rgba[::2, ::2, :3] = [(10, 10, 10), (21, 21, 21), (32, 32, 32), (43, 43, 43),
                          (54, 54, 54), (65, 65, 65), (76, 76, 76)]
    rgb = rgba[::2, ::2, :3]
    transform = ChannelMixerOperation().preview_transform({
        "red_red": 0, "green_green": 0, "blue_blue": 0, "preserve_luminosity": True,
    }, None)
    seen = []
    rescale = channel_mixer.rescale_to_luma

    def track(mixed, map_luma):
        seen.append(mixed.shape)
        return rescale(mixed, map_luma)

    monkeypatch.setattr(channel_mixer, "rescale_to_luma", track)
    np.testing.assert_array_equal(transform(rgb), rgb)
    assert seen == [(4, 3), (3, 3), (4, 3), (3, 3)]

    token = CancelToken()
    seen.clear()

    def cancel_after_one(mixed, map_luma):
        result = track(mixed, map_luma)
        token.cancel()
        return result

    monkeypatch.setattr(channel_mixer, "rescale_to_luma", cancel_after_one)
    with cancel_scope(token), pytest.raises(Cancelled):
        transform(rgb)
    assert seen == [(4, 3)]


@pytest.mark.parametrize("preserve", [False, True])
def test_mixer_planar_scratch_matches_interleaved_reference_across_chunks(monkeypatch, preserve):
    from daubed.core.palette_ops import luma_values
    from daubed.core.tone_curve import rescale_to_luma

    monkeypatch.setattr(channel_mixer, "_MIX_CHUNK", 127)
    rgba = np.random.default_rng(385).integers(0, 256, (31, 24, 4), dtype=np.uint8)
    rgb = rgba[::-2, ::2, :3]
    rgb[0, 0] = 0
    rgb.flags.writeable = False
    before = rgb.copy()
    # The matrix hits negative and positive clipping, a half-up tie on black,
    # and a black mix for some nonblack inputs, without sharing production math.
    rgb_base = np.asarray(before, dtype=np.int64)
    r, g, b = np.moveaxis(rgb_base, -1, 0)
    result = np.stack((-200 * r + 37 * g - 2 * b + 50 * 255,
                       -150 * r + 166 * b - 48 * 255,
                       97 * r - 200 * g + 12 * b - 124 * 255), axis=-1)
    expected = np.clip((result + 50) // 100, 0, 255).astype(np.uint8)
    if preserve:
        expected = rescale_to_luma(expected, lambda _old: luma_values(before))
    transform = ChannelMixerOperation().preview_transform({
        "red_red": -200, "red_green": 37, "red_blue": -2, "red_constant": 50,
        "green_red": -150, "green_green": 0, "green_blue": 166, "green_constant": -48,
        "blue_red": 97, "blue_green": -200, "blue_blue": 12, "blue_constant": -124,
        "preserve_luminosity": preserve,
    }, None)
    np.testing.assert_array_equal(transform(rgb), expected)
    np.testing.assert_array_equal(rgb, before)


def test_mixer_feather_writes_hidden_rgb_only_at_full_coverage():
    pixel = (10, 40, 90, 0)
    doc = _rgba([[pixel] * 5])
    doc.selection = Selection.from_coverage(Rect(0, 0, 5, 1),
                                            np.array([[255, 0, 1, 127, 255]], dtype=np.uint8))
    assert ChannelMixerOperation().apply(doc, {"mode": "swap"})
    swapped = (90, 40, 10, 0)
    np.testing.assert_array_equal(
        doc.active_layer.pixels, [[swapped, pixel, pixel, pixel, swapped]]
    )


def test_indexed_mixer_selection_refuses_headless_and_leaves_palette_unchanged():
    doc = _indexed()
    doc.selection = Selection.from_rect(Rect(0, 0, 1, 1))
    op = ChannelMixerOperation()
    values = {"mode": "swap"}
    before = doc.palette
    reason = (
        "This adjustment recolours the whole palette; a selection cannot narrow that. Deselect "
        "first."
    )
    availability = op.can_run(doc, values)
    # Exercise the headless command path as well as the preflight availability.
    macro = Macro(name="channel_test", title="Channel test", steps=(MacroStep(op.name, values),))
    outcome = replay(macro, doc, {op.name: type(op)})
    changed = op.apply(doc, values)
    assert outcome.refused_at == 0
    assert outcome.reason == f"Step 1 (Channel Mixer): {reason}"
    assert not availability.enabled and availability.reason == reason
    assert not changed
    assert doc.palette is before
    assert not doc.history.undo_items()


def test_mixer_edits_shared_palette_once_and_undo_redo_preserve_indices():
    doc = _indexed()
    before = doc.palette.entries.copy()
    layers = [layer.pixels.copy() for layer in doc.layers]
    revisions = [layer.revision for layer in doc.layers]
    op = ChannelMixerOperation()
    assert op.can_run(doc).enabled
    assert op.apply(doc, {"mode": "swap"})
    after = [[90, 40, 10, 255], [12, 77, 20, 64], [90, 40, 10, 0],
             [11, 52, 90, 255], [31, 53, 71, 255]]

    def check(entries):
        np.testing.assert_array_equal(doc.palette.entries, entries)
        assert len(doc.palette) == 5 and doc.palette.trns_length == 4
        for layer, indices, revision in zip(doc.layers, layers, revisions):
            np.testing.assert_array_equal(layer.pixels, indices)
            assert layer.revision == revision

    assert len(doc.history.undo_items()) == 1
    check(after)
    doc.history.undo(doc)
    check(before)
    doc.history.redo(doc)
    check(after)


@pytest.mark.parametrize("selected", [False, True])
def test_luma_to_alpha_multiplies_existing_alpha(selected):
    row = [(0, 0, 0, 255), (255, 255, 255, 203), (255, 0, 0, 255),
           (0, 255, 0, 255), (0, 0, 255, 255), (128, 128, 128, 64), (20, 140, 200, 0)]
    doc = _rgba([row, row])
    if selected:
        doc.selection = Selection.from_rect(Rect(0, 0, len(row), 1))
    op = LumaAlphaOperation()
    preview = op.preview_window({}, doc)(doc.rect)
    assert op.apply(doc, {}, NULL_PROGRESS)
    assert doc.active_layer.pixels[0, 5, 3] == 32
    expected = [(0, 0, 0, 0), (255, 255, 255, 203), (255, 0, 0, 76),
                (0, 255, 0, 150), (0, 0, 255, 29), (128, 128, 128, 32), (20, 140, 200, 0)]
    np.testing.assert_array_equal(
        doc.active_layer.pixels, [expected, row if selected else expected]
    )
    np.testing.assert_array_equal(preview, doc.active_layer.pixels)


def test_luma_lift_clips_saturated_channels_and_leaves_hidden_and_zero_luma_rgb():
    doc = _rgba([[(128, 128, 128, 255), (255, 32, 0, 128), (1, 0, 0, 55), (20, 140, 200, 0)]])
    op = LumaAlphaOperation()
    assert op.apply(doc, {"lift_rgb": True}, NULL_PROGRESS)
    np.testing.assert_array_equal(doc.active_layer.pixels, [[
        (255, 255, 255, 128), (255, 86, 0, 48), (1, 0, 0, 0), (20, 140, 200, 0),
    ]])


def test_alpha_to_grey_makes_hidden_rgb_visible_as_opaque_black_and_undoes():
    source = [[(20, 140, 200, 0), (90, 10, 40, 64), (10, 40, 90, 255)]]
    doc = _rgba(source)
    expected = [[(0, 0, 0, 255), (64, 64, 64, 255), (255, 255, 255, 255)]]
    op = LumaAlphaOperation()
    values = {"mode": "alpha_to_grey", "lift_rgb": True}
    preview = op.preview_window(values, doc)(doc.rect)
    assert op.apply(doc, values, NULL_PROGRESS)
    assert tuple(doc.active_layer.pixels[0, 0]) == (0, 0, 0, 255)
    np.testing.assert_array_equal(preview, expected)
    np.testing.assert_array_equal(doc.active_layer.pixels, expected)
    assert len(doc.history.undo_items()) == 1
    doc.history.undo(doc)
    np.testing.assert_array_equal(doc.active_layer.pixels, source)
    doc.history.redo(doc)
    np.testing.assert_array_equal(doc.active_layer.pixels, expected)


def test_alpha_to_grey_feather_is_premultiplied_and_preview_is_pointwise():
    doc = _rgba([[(20, 140, 200, 0)] * 3 + [(200, 10, 40, 128), (20, 140, 200, 0)]])
    doc.selection = Selection.from_coverage(Rect(0, 0, 5, 1),
                                            np.array([[255, 0, 1, 127, 255]], dtype=np.uint8))
    op = LumaAlphaOperation()
    values = {"mode": "alpha_to_grey"}
    render = op.preview_window(values, doc)
    expected = [[(0, 0, 0, 255), (20, 140, 200, 0), (0, 0, 0, 1), (152, 88, 98, 191),
                 (0, 0, 0, 255)]]
    np.testing.assert_array_equal(render(doc.rect), expected)
    assert op.is_pointwise_window(values, doc)
    np.testing.assert_array_equal(render(doc.rect, step=2), np.array(expected)[:, ::2])
    assert op.apply(doc, values, NULL_PROGRESS)
    np.testing.assert_array_equal(doc.active_layer.pixels, expected)


@pytest.mark.parametrize("operation", [ChannelMixerOperation, LumaAlphaOperation])
@pytest.mark.parametrize(("field", "value", "reason"), [("locked", True, "locked"),
                                                        ("visible", False, "hidden")])
def test_truecolour_active_layer_write_gate_refuses_directly(operation, field, value, reason):
    original = [[(20, 140, 200, 255)]]
    doc = _rgba(original)
    setattr(doc.active_layer, field, value)
    op = operation()
    assert op.can_run(doc).reason == f"Target is {reason}."
    if op.long_running:
        assert not op.apply(doc, {}, NULL_PROGRESS)
    else:
        assert not op.apply(doc, {"red_constant": 50})
    np.testing.assert_array_equal(doc.active_layer.pixels, original)
    assert not doc.history.undo_items()


def test_indexed_luma_alpha_refuses_without_converting_or_previewing():
    doc = _indexed()
    before = doc.palette
    op = LumaAlphaOperation()
    assert (
        op.can_run(doc).reason
        == "Luma / Alpha needs truecolour pixels. Use Image > Convert to Truecolour first."
    )
    assert op.preview_window({}, doc) is None
    assert not op.apply(doc, {}, NULL_PROGRESS)
    assert doc.palette is before
    assert not doc.history.undo_items()


def test_generated_luma_dialog_hides_lift_controls_without_discarding_draft(qapp):
    from daubed.ui.operation_dialog import OperationDialog

    op = LumaAlphaOperation()
    dialog = OperationDialog(op, _rgba([[(128, 128, 128, 64)]]))
    mode = dialog._resettable["mode"][1]
    lift = dialog._resettable["lift_rgb"][1]
    label = dialog._labels["lift_rgb"]
    assert [mode.itemText(i) for i in range(mode.count())] == ["Luma to Alpha", "Alpha to Grey"]
    assert "Duplicate the layer first" in mode.toolTip()
    assert "Lift RGB off black" == label.text().rstrip(":")
    assert "Strong colours can clip" in lift.toolTip()
    assert not label.isHidden() and not lift.isHidden() and lift.isEnabled()
    lift.setChecked(True)
    mode.setCurrentIndex(1)
    assert label.isHidden() and lift.isHidden() and not lift.isEnabled()
    assert dialog.values() == {"mode": "alpha_to_grey", "lift_rgb": True}
    mode.setCurrentIndex(0)
    assert not lift.isHidden() and lift.isEnabled() and lift.isChecked()
    dialog.reject()
    assert op.options == {"mode": "luma_to_alpha", "lift_rgb": False}
    dialog.deleteLater()


def test_generated_luma_dialog_reloads_a_preset_with_a_hidden_lift_value(qapp, preset_dir):
    from daubed import preset_store
    from daubed.ui.operation_dialog import OperationDialog

    values = {"mode": "alpha_to_grey", "lift_rgb": True}
    preset_store.save("Inspect mask", "luma_alpha", values, preset_dir)
    dialog = OperationDialog(LumaAlphaOperation(), _rgba([[(128, 128, 128, 64)]]))
    combo = dialog.preset_row.combo
    index = combo.findText("Inspect mask")
    assert index >= 0
    combo.setCurrentIndex(index)
    combo.activated.emit(index)
    assert dialog.values() == values
    lift = dialog._resettable["lift_rgb"][1]
    assert lift.isHidden()
    dialog._resettable["mode"][1].setCurrentIndex(0)
    assert not lift.isHidden() and lift.isChecked()
    dialog.reject()
    dialog.deleteLater()


def _donor_preview(doc, kernel):
    return kernel_preview(doc, kernel, radius=0, edge=EdgeBehaviour.CLAMP)


def _apply_donor(doc, kernel):
    return apply_kernel(
        doc, kernel, radius=0, edge=EdgeBehaviour.CLAMP, description="Alpha from Layer"
    )


@pytest.mark.parametrize(("mode", "expected"), [("alpha", [0, 64, 255]), ("luma", [0, 64, 76])])
def test_donor_assigns_raw_alpha_or_masked_luma_and_leaves_its_source_untouched(mode, expected):
    donor = Layer(
        pixels=np.array(
            [[(255, 255, 255, 0), (255, 255, 255, 64), (255, 0, 0, 255)]], dtype=np.uint8
        ),
        name="Donor",
        locked=True,
        visible=False,
        opacity=0.25,
    )
    original = [[(20, 140, 200, 102), (30, 17, 12, 128), (53, 41, 13, 0)]]
    doc = _rgba(original, donor)
    source_bytes = donor.pixels.copy()
    kernel = alpha_from_layer_kernel(donor.pixels, mode)
    assert _apply_donor(doc, kernel)
    after = [[(*pixel[:3], a) for pixel, a in zip(original[0], expected)]]
    np.testing.assert_array_equal(doc.active_layer.pixels, after)
    assert not _apply_donor(doc, kernel)
    assert len(doc.history.undo_items()) == 1
    assert doc.history.undo_items()[0].provenance is None
    doc.history.undo(doc)
    np.testing.assert_array_equal(doc.active_layer.pixels, original)
    doc.history.redo(doc)
    np.testing.assert_array_equal(doc.active_layer.pixels, after)
    np.testing.assert_array_equal(donor.pixels, source_bytes)
    assert (donor.name, donor.locked, donor.visible, donor.opacity, donor.revision) == (
        "Donor", True, False, 0.25, 0,
    )


def test_donor_hard_mask_keeps_the_hole_byte_exact_in_preview_and_commit():
    original = [[(10, 40, 90, 9), (20, 50, 80, 11), (30, 60, 70, 13)]]
    doc = _rgba(original)
    doc.selection = Selection.from_mask(doc.rect, np.array([[True, False, True]]))
    source = np.array([[(0, 0, 0, 150), (0, 0, 0, 151), (0, 0, 0, 152)]], dtype=np.uint8)
    kernel = alpha_from_layer_kernel(source, "alpha")
    preview = _donor_preview(doc, kernel)(doc.rect)
    np.testing.assert_array_equal(doc.active_layer.pixels, original)
    assert _apply_donor(doc, kernel)
    assert tuple(doc.active_layer.pixels[0, 1]) == (20, 50, 80, 11)
    np.testing.assert_array_equal(doc.active_layer.pixels, [[
        (10, 40, 90, 150), (20, 50, 80, 11), (30, 60, 70, 152),
    ]])
    np.testing.assert_array_equal(preview, doc.active_layer.pixels)


def test_donor_feather_preserves_all_rgb_even_when_blended_alpha_rounds_to_zero():
    alphas = [12, 20, 0, 2, 0, 0, 0]
    rgb = (17, 143, 253)
    doc = _rgba([[(*rgb, a) for a in alphas]])
    doc.selection = Selection.from_coverage(
        doc.rect, np.array([[255, 0, 1, 127, 127, 1, 255]], dtype=np.uint8)
    )
    source = np.array([[(255, 255, 255, a) for a in (90, 230, 255, 255, 0, 1, 30)]], dtype=np.uint8)
    kernel = alpha_from_layer_kernel(source, "alpha")
    preview = _donor_preview(doc, kernel)(doc.rect)
    assert _apply_donor(doc, kernel)
    np.testing.assert_array_equal(
        doc.active_layer.pixels, [[(*rgb, a) for a in (90, 20, 1, 128, 0, 0, 30)]]
    )
    np.testing.assert_array_equal(preview, doc.active_layer.pixels)


@pytest.mark.parametrize("mode", ["alpha", "luma"])
def test_stepped_donor_crop_matches_commit_into_odd_edge_across_tile_boundary(mode):
    w, h = 777, 12
    doc = _rgba(np.full((h, w, 4), (18, 80, 200, 23), dtype=np.uint8))
    y, x = np.ogrid[:h, :w]
    source = np.full((h, w, 4), (255, 0, 0, 255), dtype=np.uint8)
    source[..., 3] = (x + 17 * y) % 251
    crop = Rect(5, 2, w - 5, h - 2)
    kernel = alpha_from_layer_kernel(source, mode)
    preview = _donor_preview(doc, kernel)(crop, step=3)
    assert _apply_donor(doc, kernel)
    assert preview.shape == (4, 258, 4)
    np.testing.assert_array_equal(preview, doc.active_layer.pixels[2::3, 5::3])


def test_donor_cancel_after_a_tile_leaves_pixels_revision_and_history_untouched():
    original = np.full((2, 530, 4), (18, 80, 200, 23), dtype=np.uint8)
    doc = _rgba(original)
    source = np.full_like(original, (255, 0, 0, 255))
    progress = CancelAfter(2)
    kernel = alpha_from_layer_kernel(source, "luma", progress=progress)
    with pytest.raises(Cancelled):
        _apply_donor(doc, kernel)
    assert progress.calls == [(0, 3, ""), (1, 3, "")]
    np.testing.assert_array_equal(doc.active_layer.pixels, original)
    assert doc.active_layer.revision == 0
    assert not doc.history.undo_items()
