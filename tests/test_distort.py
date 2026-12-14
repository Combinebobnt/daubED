"""Geometry landmarks and operation lifecycle for the Distort effects."""

import numpy as np
import pytest

from daubed import macro_store, preset_store
from daubed.core.document import Document, PixelKind
from daubed.core.geometry import Point, Rect, Size
from daubed.core.layer import Layer
from daubed.core.palette import Palette
from daubed.core.preview import preview_for
from daubed.core.progress import NULL_PROGRESS
from daubed.core.selection import Selection
from daubed.ops.distort import SineWaveOperation, SwirlOperation, TwistOperation, WobbleOperation
from daubed.ops.macro import Macro, MacroStep, replay
from daubed.ops.over_layers import apply_over_layers


def _indexed(pixels, count=256, *, clear=None):
    entries = np.repeat(np.arange(count, dtype=np.uint8)[:, None], 4, axis=1)
    entries[:, 3] = 255
    if clear is not None:
        entries[clear, 3] = 0
    h, w = pixels.shape
    return Document(size=Size(w, h), kind=PixelKind.INDEX8, layers=[Layer(pixels=pixels)],
                    palette=Palette(entries=entries), save_bit_depth=4 if count <= 16 else 8)


@pytest.mark.parametrize("cls, size, values, dest, source", [
    (TwistOperation, (9, 9), {"angle": 180}, (6, 6), (6, 2)),
    (TwistOperation, (9, 9), {"angle": -180}, (6, 6), (2, 6)),
    (SwirlOperation, (25, 25), {"angle": 180, "radius": 80}, (17, 12), (12, 7)),
    (SwirlOperation, (25, 25), {"angle": 180, "radius": 80}, (22, 12), (22, 12)),
    (SwirlOperation, (20, 21), {"angle": 180, "radius": 80, "centre_x": 100},
     (15, 10), (19, 14)),
    (WobbleOperation, (25, 25), {"amplitude": 8}, (20, 12), (16, 12)),
    (WobbleOperation, (25, 25), {"phase": 105}, (12, 12), (12, 12)),
    (SineWaveOperation, (9, 9), {"amplitude_x": 2, "amplitude_y": 4,
                               "wavelength_x": 16, "wavelength_y": 16}, (4, 4), (2, 0)),
    (SineWaveOperation, (9, 9), {"amplitude_x": 2, "amplitude_y": 4,
                               "phase_y": 270}, (0, 0), (0, 4)),
])
def test_landmark_reads_the_named_source(cls, size, values, dest, source):
    w, h = size
    xx, yy = np.meshgrid(np.arange(w, dtype=np.uint8), np.arange(h, dtype=np.uint8))
    for coords, want in zip((xx, yy), source):
        doc = _indexed(coords)
        out = cls().preview_window(values, doc)(doc.rect)
        assert out[dest[1], dest[0]] == want


def test_supersampling_keeps_white_on_the_swirl_rim():
    pixels = np.zeros((25, 25, 4), dtype=np.uint8)
    pixels[..., 3] = 255
    pixels[12, 22] = 255
    doc = Document(size=Size(25, 25), kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels)])
    render = SwirlOperation().preview_window(
        {"angle": 180, "radius": 80, "sampling": "supersample"}, doc
    )
    np.testing.assert_array_equal(render(Rect(21, 12, 3, 1))[0, 1], (255, 255, 255, 255))


@pytest.mark.parametrize("cls, values", [
    (SineWaveOperation, {"amplitude_y": 10.8, "phase_y": 46}),
    (SwirlOperation, {"radius": 150, "angle": -231}),
    (TwistOperation, {"angle": 300}),
    (WobbleOperation, {"amplitude": 10, "wavelength": 24}),
])
@pytest.mark.parametrize("indexed", [True, False])
def test_selected_apply_matches_preview_and_undo_preserves_metadata(cls, values, indexed):
    rng = np.random.default_rng(353)
    if indexed:
        doc = _indexed(rng.integers(0, 7, (39, 47), dtype=np.uint8), count=7, clear=5)
        selection = Selection.from_rect(Rect(2, 6, 41, 30))
    else:
        source = rng.integers(0, 256, (39, 47, 4), dtype=np.uint8)
        doc = Document(size=Size(47, 39), kind=PixelKind.RGBA8, layers=[Layer(pixels=source)])
        bounds = Rect(2, 6, 41, 30)
        selection = Selection.from_coverage(bounds, rng.integers(0, 128, (30, 41), dtype=np.uint8))
    doc.selection = selection
    doc.offsets = Point(-4, 27)
    operation = cls()
    settings = {**values, "edge": "transparent", "sampling": "supersample"}
    if cls is not SineWaveOperation:
        settings.update(centre_x=-37, centre_y=45)
    original = doc.active_layer.pixels.copy()
    metadata = (doc.palette, doc.size, doc.selection, doc.save_bit_depth, doc.offsets)
    render = preview_for(operation, settings, doc).render
    out = render(doc.rect)
    assert not np.array_equal(out, original)
    settings["edge"] = "mirror"
    np.testing.assert_array_equal(render(doc.rect), out)
    np.testing.assert_array_equal(doc.active_layer.pixels, original)
    assert not doc.history.undo_items()
    assert operation.apply(doc, {**settings, "edge": "transparent"}, NULL_PROGRESS)
    assert [item.description for item in doc.history.undo_items()] == [operation.title[:-3]]
    np.testing.assert_array_equal(doc.active_layer.pixels, out)
    assert doc.history.undo(doc)
    np.testing.assert_array_equal(doc.active_layer.pixels, original)
    assert doc.history.redo(doc)
    np.testing.assert_array_equal(doc.active_layer.pixels, out)
    assert metadata == (doc.palette, doc.size, doc.selection, doc.save_bit_depth, doc.offsets)


@pytest.mark.parametrize("cls, zero", [
    (SwirlOperation, {"angle": 0}), (TwistOperation, {"angle": 0}),
    (WobbleOperation, {"amplitude": 0}), (SineWaveOperation, {"amplitude_x": 0}),
])
def test_zero_strength_and_ineffective_output_leave_no_undo(cls, zero):
    pixels = np.full((7, 9, 4), [18, 57, 231, 0], dtype=np.uint8)
    doc = Document(size=Size(9, 7), kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels)])
    doc.selection = Selection.from_coverage(doc.rect, np.full((7, 9), 47, dtype=np.uint8))
    op = cls()
    before = pixels.copy()
    rev = doc.active_layer.revision
    assert not op.apply(doc, {**zero, "sampling": "supersample"}, NULL_PROGRESS)
    np.testing.assert_array_equal(doc.active_layer.pixels, before)
    assert doc.active_layer.revision == rev and not doc.history.undo_items()
    flat = _indexed(np.zeros((3, 5), dtype=np.uint8), 1)
    assert not op.apply(flat, {"edge": "transparent"}, NULL_PROGRESS)
    assert flat.save_bit_depth == 4 and not flat.history.undo_items()


@pytest.mark.parametrize("cls, zero, end", [
    (SineWaveOperation, {"phase_x": 0, "phase_y": 0}, {"phase_x": 360, "phase_y": 360}),
    (WobbleOperation, {"phase": 0}, {"phase": 360}),
])
def test_a_full_turn_of_phase_is_byte_exactly_phase_zero(cls, zero, end):
    doc = _indexed(np.arange(121, dtype=np.uint8).reshape(11, 11))
    op = cls()
    np.testing.assert_array_equal(op.preview_window(zero, doc)(doc.rect),
                                  op.preview_window(end, doc)(doc.rect))


def test_preset_and_macro_keep_requested_settings_across_palettes_and_sizes(tmp_path):
    op = SineWaveOperation()
    name = op.name
    settings = {"edge": "transparent", "sampling": "supersample", "amplitude_x": 3.2, "phase_x": 90}
    preset_store.save("Tide", name, settings, tmp_path)
    presets, failures = preset_store.load_all(tmp_path, name)
    assert not failures and presets[0].values == settings
    macro_store.save(Macro("tide", "Tide", (MacroStep(name, presets[0].values),)), tmp_path)
    macros, failures = macro_store.load_all(tmp_path)
    assert not failures
    macro = macros[0]
    for clear, size in [(None, 5), (5, 7)]:
        source = np.zeros((3, size), dtype=np.uint8)
        source[:, 1::2] = 2
        doc = _indexed(source, 6, clear=clear)
        edge = op.option_state_at("edge", settings, doc)
        quality = op.option_state_at("sampling", settings, doc)
        assert not quality.enabled and quality.value == "nearest" and quality.reason
        assert edge.value == ("clamp" if clear is None else "transparent")
        assert bool(edge.disabled_choices) == (clear is None)
        expected = op.preview_window({**settings, "edge": edge.value}, doc)(doc.rect)
        assert expected[0, 0] == (0 if clear is None else 5)
        assert replay(macro, doc).applied == 1
        np.testing.assert_array_equal(doc.active_layer.pixels, expected)
    assert macro.steps[0].values == settings


def test_selected_layers_warp_their_own_sources_and_share_one_undo():
    lower = np.arange(63, dtype=np.uint8).reshape(7, 9)
    upper = 2 * lower
    doc = _indexed(lower.copy())
    doc.layers.append(Layer(pixels=upper.copy()))
    op = SineWaveOperation()
    values = {"phase_x": 90, "amplitude_x": 2, "edge": "wrap"}
    for field, value, reason in [("locked", True, "locked"), ("visible", False, "hidden")]:
        setattr(doc.layers[1], field, value)
        with pytest.raises(ValueError, match=reason):
            apply_over_layers(op, doc, [0, 1], values, describe=str)
        setattr(doc.layers[1], field, not value)
    assert not doc.history.undo_items()
    spec = preview_for(op, values, doc, layers=[0, 1])
    rendered = {part.layer_uid: part.render(doc.rect) for part in spec.parts}
    outcome = apply_over_layers(
        op, doc, [0, 1], values, describe=lambda n: f"Sine Wave ({n} layers)"
    )
    assert outcome.changed == 2 and doc.active_index == 0
    for original, layer in zip((lower, upper), doc.layers, strict=True):
        # The first row shifts exactly two columns; layer 1 never reads layer 0.
        np.testing.assert_array_equal(layer.pixels[0], np.roll(original[0], 2))
        np.testing.assert_array_equal(layer.pixels, rendered[layer.uid])
    assert [item.description for item in doc.history.undo_items()] == ["Sine Wave (2 layers)"]
    assert doc.history.undo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, lower)
    np.testing.assert_array_equal(doc.layers[1].pixels, upper)
