"""Pixel-exact Nearest, and compatibility for saved distortion settings."""

import json
from pathlib import Path

import numpy as np
import pytest

from daubed import macro_store, preset_store
from daubed.core.document import Document, PixelKind
from daubed.core.edges import EdgeBehaviour
from daubed.core.geometry import Rect, Size
from daubed.core.layer import Layer
from daubed.core.options import IntOption, OptionHolder
from daubed.core.palette import Palette
from daubed.core.warp import sample_warp
from daubed.ops import OPERATIONS
from daubed.ops.macro import Macro, MacroStep, describe_steps, prepare, replay, short_description
from daubed.scripting import ScriptContext, ScriptEntry, run_script
from daubed.ui.operation_dialog import OperationDialog


def _document(pixels, palette=None):
    height, width = pixels.shape[:2]
    return Document(size=Size(width, height), layers=[Layer(pixels=pixels)], palette=palette,
                    kind=PixelKind.RGBA8 if palette is None else PixelKind.INDEX8)


@pytest.mark.parametrize("edge", list(EdgeBehaviour))
@pytest.mark.parametrize("name, settings", [
    ("twist", {"angle": 157, "centre_x": 13}),
    ("swirl", {"angle": 179, "radius": 100}),
    ("wobble", {"amplitude": 9, "phase": 137}),
    ("sine_wave", {"amplitude_x": 5.3, "amplitude_y": 3.7, "phase_y": 190}),
    ("jitter", {"amount": 5.9, "spacing": 3, "seed": 17}),
    ("jitter", {"mode": "melt", "angle": 37, "amount": 7.1, "seed": 17}),
    ("dents", {"strength": 9.2, "scale": 8, "seed": 17}),
    ("kaleidoscope", {"segments": 4, "rotation": 37, "centre_x": 61}),
    ("skew", {"angle_x": 23, "angle_y": -28}),
    ("perspective_3d", {"tilt_x": 32, "tilt_y": 34, "fov": 50}),
])
def test_nearest_matches_indexed_geometry(name, settings, edge):
    rng = np.random.default_rng(417)
    entries = rng.integers(0, 256, (16, 4), dtype=np.uint8)
    entries[:, 3] = 255
    # Indexed Transparent fills with index 5; the RGBA fill is clear black.
    entries[5] = 0
    indices = rng.integers(0, 16, (27, 31), dtype=np.uint8)
    indexed = _document(indices, Palette(entries=entries))
    rgba = _document(entries[indices])
    op = OPERATIONS[name]()
    settings = dict(settings, edge=edge.value)
    # A held smooth request must not change indexed sampling.
    expected = op.preview_window(dict(settings, sampling="supersample"), indexed)(indexed.rect)
    actual = op.preview_window(dict(settings, sampling="nearest"), rgba)(rgba.rect)
    assert not np.array_equal(expected, indices)
    np.testing.assert_array_equal(actual, entries[expected])


def _checkerboard():
    yy, xx = np.indices((15, 15))
    return np.array([(190, 10, 0, 255), (10, 180, 240, 255)], np.uint8)[(xx + yy) % 2]


def test_nearest_adds_no_colours_where_bilinear_blends():
    pixels = _checkerboard()
    doc = _document(pixels)
    op = OPERATIONS["skew"]()
    settings = {"angle_x": 20, "edge": "transparent"}

    def colours(values):
        result = op.preview_window(settings | values, doc)(doc.rect)
        return set(map(tuple, result.reshape(-1, 4)))

    allowed = set(map(tuple, pixels.reshape(-1, 4))) | {(0, 0, 0, 0)}
    assert colours({"sampling": "nearest"}) <= allowed
    assert colours({"sampling": "bilinear"}) - allowed


def test_nearest_broadcasts_a_single_donor_and_keeps_hidden_rgb():
    source = np.array([[(1, 2, 3, 255), (170, 63, 4, 0)]], dtype=np.uint8)
    rect = Rect(0, 0, 4, 6)
    out = sample_warp(source, rect, lambda x, y: (1.1, 0.9), sampling="nearest")
    assert out.shape == (6, 4, 4)
    assert np.all(out == source[0, 1])
    out[0, 0] = 0
    assert tuple(source[0, 1]) == (170, 63, 4, 0)


def test_nearest_does_not_drop_box_mix_and_unknown_sampling_is_refused():
    source = np.full((3, 3, 4), 255, dtype=np.uint8)
    source[1, 1, :3] = 3
    rect = Rect(1, 1, 1, 1)

    def identity(x, y):
        return x, y

    out = sample_warp(source, rect, identity, sampling="nearest", box_mix=100)
    assert tuple(out[0, 0]) == (227, 227, 227, 255)
    with pytest.raises(ValueError, match="unknown warp sampling"):
        sample_warp(source, rect, identity, sampling="bicubic")


def test_sampling_choices_default_to_nearest_and_keep_the_indexed_request():
    op = OPERATIONS["skew"]()
    option = op.find_option("sampling")
    assert (option.label, option.default, option.choices) == (
        "Sampling", "nearest",
        (("nearest", "Nearest Neighbor"), ("bilinear", "Bilinear"),
         ("supersample", "Supersampling")),
    )
    assert "four blended samples per pixel" in option.tip_for("supersample")
    assert op.options["sampling"] == "nearest"
    op.set_option("sampling", "supersample")
    indexed = _document(np.zeros((2, 2), np.uint8), Palette(entries=np.full((2, 4), 255, np.uint8)))
    state = op.option_state("sampling", indexed)
    assert not state.enabled and state.value == "nearest"
    assert "without averaging" in state.reason
    assert op.options["sampling"] == "supersample"


_LEGACY_SAMPLING = [
    ({"supersample": True}, "supersample"),
    ({"supersample": False}, "bilinear"),
    ({"supersample": True, "sampling": "nearest"}, "nearest"),
    ({"supersample": 1}, None),
]


@pytest.mark.parametrize("legacy, sampling", _LEGACY_SAMPLING)
def test_legacy_sampling_loads_without_rewriting_preset(preset_dir, legacy, sampling):
    raw = {"angle_x": 20, **legacy}
    folder = preset_dir / "skew"
    folder.mkdir(parents=True)
    path = folder / "old.json"
    before = json.dumps({"format": preset_store.FORMAT, "version": preset_store.VERSION,
                         "operation": "skew", "name": "Old look", "values": raw})
    path.write_text(before, encoding="utf-8")
    (preset,), failures = preset_store.load_all(preset_dir, "skew")
    assert not failures
    assert preset.values == ({"angle_x": 20} if sampling is None else
                             {"angle_x": 20, "sampling": sampling})
    assert path.read_text(encoding="utf-8") == before


@pytest.mark.parametrize("legacy, sampling", _LEGACY_SAMPLING)
def test_legacy_sampling_loads_without_rewriting_macro_step(macro_dir, legacy, sampling):
    raw = {"angle_x": 20, **legacy}
    macro_dir.mkdir(parents=True)
    path = macro_dir / "old.json"
    before = json.dumps({"format": "daubED macro", "version": 1, "title": "Old look",
                         "steps": [{"operation": "skew", "values": raw}]})
    path.write_text(before, encoding="utf-8")
    (macro,), failures = macro_store.load_all(macro_dir)
    assert not failures
    step = macro.steps[0]
    ((_, resolved),), index, reason = prepare(macro, OPERATIONS)
    assert index is None and not reason
    assert resolved["sampling"] == (sampling or "nearest")
    assert "supersample" not in resolved
    assert step.values == raw
    doc = _document(_checkerboard())
    op = OPERATIONS["skew"]()
    renders = {mode: op.preview_window({"angle_x": 20, "sampling": mode}, doc)(doc.rect)
               for mode in ("nearest", "bilinear", "supersample")}
    assert len({image.tobytes() for image in renders.values()}) == 3
    assert replay(macro, doc).applied == 1
    np.testing.assert_array_equal(doc.active_layer.pixels, renders[sampling or "nearest"])
    assert path.read_text(encoding="utf-8") == before
    if sampling == "bilinear":
        assert "Sampling Bilinear" in describe_steps(macro)[0]
        assert "Sampling Bilinear (default)" not in describe_steps(macro)[0]
        assert "Sampling Bilinear" in short_description(step)


def test_legacy_preset_drives_the_dialog_preview(qapp, preset_dir):
    folder = preset_dir / "skew"
    folder.mkdir(parents=True)
    (folder / "old.json").write_text(json.dumps({
        "format": preset_store.FORMAT, "version": preset_store.VERSION, "operation": "skew",
        "name": "Old look", "values": {"angle_x": 20, "supersample": False},
    }), encoding="utf-8")
    doc = _document(_checkerboard())
    op = OPERATIONS["skew"]()
    pushed = []
    dialog = OperationDialog(op, doc, preview=pushed.append)
    try:
        combo = dialog.preset_row.combo
        old = combo.findText("Old look")
        assert old >= 0
        combo.setCurrentIndex(old)
        combo.activated.emit(old)
        assert dialog.values()["sampling"] == "bilinear"
        expected = op.preview_window({"angle_x": 20, "sampling": "bilinear"}, doc)(doc.rect)
        np.testing.assert_array_equal(pushed[-1].render(doc.rect), expected)
    finally:
        dialog.deleteLater()


def test_a_duck_typed_operation_without_upgrade_loads_presets_and_macros(preset_dir):
    class Duck(OptionHolder):
        def options_schema(self):
            return (IntOption("value", "Value", 0, 9, 0),)

        def follow_edit(self, values, name):
            return values

    operations = {"duck": Duck}
    raw = {"value": 7}
    preset_store.save("Duck", "duck", raw, preset_dir, operations)
    (preset,), failures = preset_store.load_all(preset_dir, "duck", operations)
    assert not failures and preset.values == raw
    ((operation, values),), index, reason = prepare(
        Macro("duck", "Duck", (MacroStep("duck", raw),)), operations)
    assert index is None and not reason
    assert values == operation.options == raw


def test_scripts_name_sampling_in_the_obsolete_keyword_error():
    doc = _document(np.zeros((2, 2, 4), dtype=np.uint8))
    outcome = run_script(ScriptEntry("sample", "Sample", Path("sample.py")),
                         b'daub.run_operation("skew", supersample=True)', ScriptContext([doc], doc))
    assert "ScriptError: Skew has no option 'supersample'" in outcome.error
    assert "it takes edge, sampling" in outcome.error
