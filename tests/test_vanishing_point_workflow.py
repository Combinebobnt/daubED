"""Selection, history and portable settings for Vanishing Point."""

from pathlib import Path

import numpy as np
import pytest

from daubed import macro_store, preset_store, scripting
from daubed.core.geometry import Point, Rect
from daubed.core.history import commands
from daubed.core.palette import Palette
from daubed.core.preview import LayersPreview, preview_for
from daubed.core.progress import NULL_PROGRESS, CancelAfter, Cancelled, RecordingProgress
from daubed.core.selection import Selection
from daubed.core.stamp import blend_through
from daubed.ops.macro import Macro, MacroStep, replay
from daubed.ops.over_layers import apply_over_layers
from daubed.ops.vanishing_point import VanishingPointOperation
from tests.test_warp import _document

_NAME = "vanishing_point"
_PORTABLE = dict(near_edge="right", vanish_x=41, vanish_y=67, far_edge=38,
                 edge="mirror", sampling="bilinear", beyond="fill", fog=29,
                 fill_colour=(19, 101, 213, 117), fill_index=7)


def _palette():
    entries = np.array([(17*i, 29*i, 7*i, 255) for i in range(8)], dtype=np.uint8)
    entries[5, 3] = 0
    entries[6] = entries[5]
    entries[7] = entries[2]
    return Palette(entries)


@pytest.mark.parametrize("packed", [False, True], ids=["rect", "packed"])
@pytest.mark.parametrize("donor", [7, 6], ids=["duplicate-colour", "secondary-clear"])
def test_indexed_selection_masks_destinations_not_donors(packed, donor):
    source = np.full((9, 13), 2, dtype=np.uint8)
    source[2, :] = donor
    doc = _document(source, palette=_palette(), depth=4)
    op = VanishingPointOperation()
    values = dict(vanish_y=25, far_edge=40)
    unmasked = op.preview_window(values, doc)(doc.rect)

    bounds = Rect(5, 5, 3, 2)
    if packed:
        mask = np.array([[True, False, True], [False, True, False]])
        doc.selection = Selection.from_mask(bounds, mask)
        assert doc.selection.packed is not None
        assert unmasked[5, 6] == donor != source[5, 6]
    else:
        mask = np.ones((bounds.h, bounds.w), dtype=bool)
        doc.selection = Selection.from_rect(bounds)

    # A selected destination reads the distinct index outside the selection.
    assert unmasked[5, 5] == donor != source[5, 5]
    assert unmasked[0, 0] != source[0, 0]
    expected = source.copy()
    np.copyto(expected[bounds.slices()], unmasked[bounds.slices()], where=mask)
    np.testing.assert_array_equal(op.preview_window(values, doc)(doc.rect), expected)
    np.testing.assert_array_equal(doc.active_layer.pixels, source)
    assert not doc.history.undo_items()
    assert op.apply(doc, values, NULL_PROGRESS)
    np.testing.assert_array_equal(doc.active_layer.pixels, expected)


@pytest.fixture
def layered_rgba():
    originals = np.random.default_rng(419).integers(0, 256, (2, 9, 13, 4), dtype=np.uint8)
    doc = _document(originals[1], lower=originals[0])
    doc.active_index = 0
    return doc, originals


def test_feathered_preview_matches_grouped_apply_and_undo_redo(layered_rgba):
    doc, originals = layered_rgba
    op = VanishingPointOperation()
    values = dict(vanish_x=36, vanish_y=42, sampling="filtered")
    unmasked = preview_for(op, values, doc, layers=[0, 1])
    assert isinstance(unmasked, LayersPreview)
    candidates = [part.render(doc.rect) for part in unmasked.parts]

    coverage = np.zeros(originals.shape[1:3], dtype=np.uint8)
    coverage[1:-1, 2:-2] = [255, 0, 64, 64, 128, 192, 192, 0, 255]
    selection = Selection.from_coverage(doc.rect, coverage)
    doc.selection = selection
    partial = (coverage > 0) & (coverage < 255)
    expected = [blend_through(source, candidate, coverage)
                for source, candidate in zip(originals, candidates, strict=True)]
    for painted, source, candidate in zip(expected, originals, candidates, strict=True):
        changed = np.any(painted[partial] != source[partial], axis=1)
        not_full = np.any(painted[partial] != candidate[partial], axis=1)
        assert np.any(changed & not_full)

    revisions = [layer.revision for layer in doc.layers]
    preview = preview_for(op, values, doc, layers=[0, 1])
    assert isinstance(preview, LayersPreview)
    assert [part.layer_uid for part in preview.parts] == [layer.uid for layer in doc.layers]
    rendered = [part.render(doc.rect) for part in preview.parts]
    np.testing.assert_array_equal(rendered, expected)
    np.testing.assert_array_equal([layer.pixels for layer in doc.layers], originals)
    assert [layer.revision for layer in doc.layers] == revisions
    assert not doc.history.undo_items()

    outcome = apply_over_layers(
        op, doc, [0, 1], values, describe=lambda n: f"Vanishing Point ({n} layers)"
    )
    assert outcome.changed == 2 and outcome.no_ops == 0
    assert [item.description for item in doc.history.undo_items()] == ["Vanishing Point (2 layers)"]
    np.testing.assert_array_equal([layer.pixels for layer in doc.layers], rendered)
    assert doc.active_index == 0
    assert doc.history.undo(doc)
    assert not doc.history.undo_items()
    np.testing.assert_array_equal([layer.pixels for layer in doc.layers], originals)
    assert doc.history.redo(doc)
    np.testing.assert_array_equal([layer.pixels for layer in doc.layers], rendered)
    assert doc.selection is selection


@pytest.mark.parametrize(
    "flag, value, reason", [("visible", False, "hidden"), ("locked", True, "locked")]
)
def test_group_refuses_a_hidden_or_locked_member_before_writing(layered_rgba, flag, value, reason):
    doc, originals = layered_rgba
    setattr(doc.layers[1], flag, value)
    revisions = [layer.revision for layer in doc.layers]
    progress = RecordingProgress()
    with pytest.raises(ValueError, match=reason):
        apply_over_layers(
            VanishingPointOperation(), doc, [0, 1], {}, progress=progress, describe=str
        )
    assert not progress.calls
    assert not doc.history.undo_items()
    assert doc.active_index == 0
    assert [layer.revision for layer in doc.layers] == revisions
    np.testing.assert_array_equal([layer.pixels for layer in doc.layers], originals)


def test_cancelled_apply_publishes_no_pixels_or_history_and_preserves_redo():
    source = np.random.default_rng(419).integers(0, 256, (9, 137, 4), dtype=np.uint8)
    doc = _document(source)
    offsets = Point(5, -19)
    assert commands.set_offsets(doc, offsets)
    pending = doc.history.undo(doc)
    revision = doc.active_layer.revision
    progress = CancelAfter(2)

    with pytest.raises(Cancelled):
        VanishingPointOperation().apply(doc, _PORTABLE, progress)
    assert progress.calls[0][0] == 0 < progress.calls[-1][0]
    np.testing.assert_array_equal(doc.active_layer.pixels, source)
    assert doc.active_layer.revision == revision and not doc.history.undo_items()
    assert pending is not None and doc.history.redo(doc) is pending
    assert doc.offsets == offsets


@pytest.fixture(scope="module")
def saved_settings(tmp_path_factory):
    root = tmp_path_factory.mktemp("vanishing-point-settings")
    preset_store.save("Receding wall", _NAME, _PORTABLE, root)
    presets, errors = preset_store.load_all(root, _NAME)
    assert not errors, errors
    preset, = presets
    assert preset.values == _PORTABLE

    recorded = Macro("wall", "Receding wall", (MacroStep(_NAME, preset.values),))
    macro_store.save(recorded, root)
    macros, errors = macro_store.load_all(root)
    assert not errors, errors
    macro, = macros
    assert macro == recorded
    return preset, macro


def _portable_document(kind, w, h):
    rng = np.random.default_rng(419)
    if kind == "indexed":
        return _document(rng.integers(0, 7, (h, w), dtype=np.uint8), palette=_palette(), depth=4)
    return _document(rng.integers(0, 256, (h, w, 4), dtype=np.uint8))


@pytest.mark.parametrize("kind", ["rgba", "indexed"])
@pytest.mark.parametrize("w, h", [(12, 9), (23, 14)])
def test_preset_and_macro_json_replay_on_each_size_and_kind(saved_settings, kind, w, h):
    preset, macro = saved_settings
    by_preset = _portable_document(kind, w, h)
    by_macro = _portable_document(kind, w, h)
    op = VanishingPointOperation()
    expected = op.preview_window(_PORTABLE, by_preset)(by_preset.rect)
    fill = _PORTABLE["fill_index" if kind == "indexed" else "fill_colour"]
    np.testing.assert_array_equal(expected[0, 0], fill)
    assert np.any(expected != fill)

    assert op.apply(by_preset, preset.values, NULL_PROGRESS)
    outcome = replay(macro, by_macro)
    assert outcome.completed and outcome.applied == 1, outcome.reason
    np.testing.assert_array_equal(by_preset.active_layer.pixels, expected)
    np.testing.assert_array_equal(by_macro.active_layer.pixels, expected)
    assert preset.values == macro.steps[0].values == _PORTABLE


@pytest.mark.parametrize("kind", ["rgba", "indexed"])
def test_run_operation_uses_the_registered_vanishing_point(kind):
    doc = _portable_document(kind, 15, 11)
    original = doc.active_layer.pixels.copy()
    expected = VanishingPointOperation().preview_window(_PORTABLE, doc)(doc.rect)
    assert not np.array_equal(expected, original)

    entry = scripting.ScriptEntry("wall", "Receding wall", Path("wall.py"))
    script = f'assert daub.run_operation("vanishing_point", **{_PORTABLE!r})\n'.encode()
    outcome = scripting.run_script(entry, script, scripting.ScriptContext([doc], doc))
    assert outcome.ok, outcome.detail
    assert outcome.changed == (doc,)
    np.testing.assert_array_equal(doc.active_layer.pixels, expected)
    assert len(doc.history.undo_items()) == 1
    assert doc.history.undo(doc)
    np.testing.assert_array_equal(doc.active_layer.pixels, original)
