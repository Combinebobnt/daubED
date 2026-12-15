"""Remove Background as an operation: the erase on both document kinds, the
indexed palette rules, selections, the Select outputs, progress and cancel,
and the window's handling of an operation that sets the selection.

The finding itself (candidates, the ring, contiguity) is pinned in
`test_background.py`; here it is checked only as the operation uses it.
"""

from __future__ import annotations

import numpy as np
import pytest

from daubed.core.document import Document
from daubed.core.geometry import Rect, Size
from daubed.core.history import commands
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.core.preview import runs_per_layer
from daubed.core.progress import CancelAfter, Cancelled, RecordingProgress
from daubed.core.selection import Selection
from daubed.ops import remove_background as rb
from daubed.ops.macro import Macro, MacroStep, check, replay
from daubed.ops.macro_commands import RegionEmpty
from daubed.ops.remove_background import (
    OUTPUT_ERASE,
    OUTPUT_SELECT_BACKGROUND,
    OUTPUT_SELECT_SUBJECT,
    RemoveBackgroundOperation,
)

ERASE = {"output": OUTPUT_ERASE}
BACKGROUND = {"output": OUTPUT_SELECT_BACKGROUND}
SUBJECT = {"output": OUTPUT_SELECT_SUBJECT}

MAGENTA = (255, 0, 255)
OUTLINE = (20, 20, 20)
FILL = (200, 150, 50)
W, H = 14, 12
#: The subject's box, and the background-coloured hole enclosed in it (4 px).
BOX = (slice(2, 10), slice(3, 11))
HOLE = (slice(5, 7), slice(6, 8))


def _box_mask():
    mask = np.zeros((H, W), dtype=bool)
    mask[BOX] = True
    return mask


def _hole_mask():
    mask = np.zeros((H, W), dtype=bool)
    mask[HOLE] = True
    return mask


def _sprite() -> np.ndarray:
    """An opaque sprite on magenta drifting up to 6 levels a channel, well
    inside the default tolerance's 20, with a pure magenta hole inside."""
    rng = np.random.default_rng(5)
    rgba = np.zeros((H, W, 4), dtype=np.uint8)
    drift = rng.integers(-6, 7, (H, W, 3))
    rgba[..., :3] = np.clip(np.array(MAGENTA) + drift, 0, 255)
    rgba[..., 3] = 255
    rgba[2:10, 3:11, :3] = OUTLINE
    rgba[3:9, 4:10, :3] = FILL
    rgba[HOLE][..., :3] = MAGENTA
    return rgba


def _rgba_document(rgba=None, layers=1) -> Document:
    rgba = _sprite() if rgba is None else rgba
    stack = [Layer(pixels=rgba.copy(), name=f"L{i}") for i in range(layers)]
    return Document(size=Size(W, H), kind=PixelKind.RGBA8, layers=stack,
                    active_index=layers - 1)


#: Transparent at 5 and at 9, 7 duplicating the key at 1, 6 within 5 levels of it.
_ENTRIES = [
    (*OUTLINE, 255), (*MAGENTA, 255), (*FILL, 255), (100, 100, 100, 255), (60, 60, 60, 255),
    (0, 0, 0, 0), (250, 5, 250, 255), (*MAGENTA, 255), (30, 90, 30, 255), (9, 9, 9, 0),
]


def _indices() -> np.ndarray:
    indices = np.full((H, W), 1, dtype=np.uint8)
    indices[BOX] = 0
    indices[3:9, 4:10] = 2
    indices[HOLE] = 1
    # Inside the background, off the sampled border.
    indices[10, 1] = 7
    indices[1, 1] = 6
    indices[1, 12] = 9
    indices[10, 6] = 5
    return indices


def _indexed_document(palette=None, *, depth=8, layers=2) -> Document:
    palette = Palette(entries=np.array(_ENTRIES, dtype=np.uint8)) if palette is None else palette
    below = np.full((H, W), 3, dtype=np.uint8)
    stack = [Layer(pixels=below, name="below")] + [
        Layer(pixels=_indices(), name=f"L{i}") for i in range(layers - 1)
    ]
    document = Document(size=Size(W, H), kind=PixelKind.INDEX8, layers=stack, palette=palette,
                        active_index=len(stack) - 1, save_bit_depth=depth)
    document.validate()
    return document


def _opaque_palette(count: int) -> Palette:
    """`count` distinct opaque entries, the key at 1."""
    entries = np.zeros((count, 4), dtype=np.uint8)
    entries[:, 0] = np.arange(count)
    entries[:, 1] = 255 - np.arange(count)
    entries[:, 2] = 7
    entries[:, 3] = 255
    entries[0] = (*OUTLINE, 255)
    entries[1] = (*MAGENTA, 255)
    entries[2] = (*FILL, 255)
    return Palette(entries=entries)


def _opaque_indexed_document(count: int, depth: int) -> Document:
    indices = np.full((H, W), 1, dtype=np.uint8)
    indices[BOX] = 0
    indices[3:9, 4:10] = 2
    palette = _opaque_palette(count)
    document = Document(size=Size(W, H), kind=PixelKind.INDEX8,
                        layers=[Layer(pixels=indices, name="L0")], palette=palette,
                        save_bit_depth=depth)
    document.validate()
    return document


def _apply(document, values, progress=None):
    return RemoveBackgroundOperation().apply(
        document, values, RecordingProgress() if progress is None else progress
    )


def _state(document):
    """Everything a run may touch, for an "unchanged" comparison."""
    history = document.history
    return (
        [layer.pixels.copy() for layer in document.layers],
        None if document.palette is None else (document.palette.entries.copy(),
                                               document.palette.trns_length),
        document.selection,
        document.save_bit_depth,
        tuple(map(id, history.undo_items())),
        tuple(map(id, history.redo_items())),
    )


def _assert_same(a, b):
    assert len(a[0]) == len(b[0])
    for left, right in zip(a[0], b[0]):
        np.testing.assert_array_equal(left, right)
    if a[1] is None:
        assert b[1] is None
    else:
        np.testing.assert_array_equal(a[1][0], b[1][0])
        assert a[1][1] == b[1][1]
    assert a[2:] == b[2:]


# ----------------------------------------------------------------------
# Truecolour
# ----------------------------------------------------------------------


def test_truecolour_erase_zeroes_the_background_alpha_and_keeps_every_rgb_byte():
    document = _rgba_document()
    before = document.layers[0].pixels.copy()
    assert _apply(document, ERASE)
    after = document.layers[0].pixels
    background = ~_box_mask()
    np.testing.assert_array_equal(after[..., :3], before[..., :3])
    assert (after[..., 3][background] == 0).all()
    np.testing.assert_array_equal(after[..., 3][~background], before[..., 3][~background])
    # A second run finds only alpha-0 pixels to erase, so records nothing.
    count = len(document.history.undo_items())
    assert not _apply(document, ERASE)
    assert len(document.history.undo_items()) == count == 1


def test_partly_transparent_pixels_end_at_zero_or_their_own_alpha():
    rgba = _sprite()
    rgba[..., 3] = np.random.default_rng(2).integers(0, 256, (H, W))
    rgba[0, :, 3] = 255
    document = _rgba_document(rgba)
    assert _apply(document, ERASE)
    after = document.layers[0].pixels
    np.testing.assert_array_equal(after[..., :3], rgba[..., :3])
    kept = after[..., 3] == rgba[..., 3]
    assert ((after[..., 3] == 0) | kept).all()
    assert kept[_box_mask()].all()
    # Every pixel outside the subject is magenta and reaches the border: all of it goes.
    assert not after[..., 3][~_box_mask()].any()


def test_enclosed_areas_follow_keep_remove_and_minimum_area():
    """Operation-level contiguity: Keep leaves the 4-pixel hole, Remove takes
    it at a minimum of 4 and leaves it at 5."""
    failures = []
    for values, hole_removed in (
        ({"enclosed": "keep", "enclosed_min": 1}, False),
        ({"enclosed": "remove", "enclosed_min": 4}, True),
        ({"enclosed": "remove", "enclosed_min": 5}, False),
    ):
        document = _rgba_document()
        _apply(document, {**ERASE, **values})
        alpha = document.layers[0].pixels[..., 3]
        expected = ~_box_mask() | (_hole_mask() if hole_removed else False)
        if not np.array_equal(alpha == 0, expected):
            failures.append(values)
    assert failures == []


def test_edges_choose_the_sampled_sides():
    """A bottom band of another colour is background only when the bottom
    edge is sampled."""
    rgba = _sprite()
    rgba[10:, :, :3] = (0, 200, 0)
    band = np.zeros((H, W), dtype=bool)
    band[10:] = True
    for edges, band_removed in (("all", True), ("top_sides", True), ("top", False),
                                ("left_right", True)):
        document = _rgba_document(rgba)
        _apply(document, {**ERASE, "edges": edges, "tolerance": 0})
        removed = document.layers[0].pixels[..., 3] == 0
        assert removed[band].all() == band_removed, edges
    # The band climbing both sides below the top row: only sampling a side reaches it.
    rgba[1:, [0, W - 1], :3] = (0, 200, 0)
    for edges, band_removed in (("top", False), ("left_right", True)):
        document = _rgba_document(rgba)
        _apply(document, {**ERASE, "edges": edges, "tolerance": 0})
        assert (document.layers[0].pixels[..., 3] == 0)[band].all() == band_removed, edges


# ----------------------------------------------------------------------
# Indexed
# ----------------------------------------------------------------------


def test_indexed_erase_writes_the_lowest_transparent_index_and_nothing_else():
    """Tolerance 0 matches indices, so the duplicate at 7 and the near key at
    6 stay; above 0 it compares colours and both go. The palette, the other
    layer and pixels already transparent are untouched at both."""
    for tolerance, also in ((0, ()), (3, (6, 7))):
        document = _indexed_document()
        entries = document.palette.entries.copy()
        trns = document.palette.trns_length
        below = document.layers[0].pixels.copy()
        before = document.layers[1].pixels.copy()
        assert _apply(document, {**ERASE, "tolerance": tolerance})
        after = document.layers[1].pixels
        removed = ~_box_mask() & np.isin(before, (1, *also))
        assert (after[removed] == 5).all(), tolerance
        np.testing.assert_array_equal(after[~removed], before[~removed])
        assert after[1, 12] == 9 and after[10, 6] == 5
        np.testing.assert_array_equal(document.palette.entries, entries)
        assert document.palette.trns_length == trns
        np.testing.assert_array_equal(document.layers[0].pixels, below)


def _assert_appended(document, before_indices):
    palette = document.palette
    assert len(palette) == 17 and tuple(palette.entries[16]) == (0, 0, 0, 0)
    assert palette.trns_length == 17
    assert document.save_bit_depth == 8
    after = document.layers[0].pixels
    background = ~_box_mask()
    assert (after[background] == 16).all()
    np.testing.assert_array_equal(after[~background], before_indices[~background])
    document.validate()


def test_an_opaque_palette_gains_a_transparent_entry_in_one_undo_step(tmp_path):
    from daubed.io.formats import load_any, save_any

    document = _opaque_indexed_document(16, depth=4)
    entries = document.palette.entries.copy()
    before = document.layers[0].pixels.copy()
    assert _apply(document, ERASE)
    assert len(document.history.undo_items()) == 1
    _assert_appended(document, before)

    document.history.undo(document)
    assert len(document.palette) == 16
    np.testing.assert_array_equal(document.palette.entries, entries)
    assert document.save_bit_depth == 4
    np.testing.assert_array_equal(document.layers[0].pixels, before)
    document.validate()

    document.history.redo(document)
    _assert_appended(document, before)

    path = tmp_path / "rip.png"
    save_any(document, path)
    loaded = load_any(path)
    np.testing.assert_array_equal(loaded.layers[0].pixels, document.layers[0].pixels)
    assert loaded.palette.alphas[16] == 0 and (loaded.palette.alphas[:16] == 255).all()


def test_a_full_opaque_palette_refuses_erase_and_still_selects():
    document = _opaque_indexed_document(256, depth=8)
    operation = RemoveBackgroundOperation()
    refusal = operation.can_run(document, ERASE)
    assert not refusal.enabled and "Colour to Transparency" in refusal.reason
    assert operation.can_open(document).enabled
    assert operation.preview_window(ERASE, document) is None
    for values, expected in ((BACKGROUND, ~_box_mask()), (SUBJECT, _box_mask())):
        document = _opaque_indexed_document(256, depth=8)
        assert operation.can_run(document, values).enabled
        assert _apply(document, values)
        assert np.array_equal(document.selection.to_mask(document.size), expected)
        assert len(document.palette) == 256


# ----------------------------------------------------------------------
# Selections
# ----------------------------------------------------------------------


def _lasso(rgba_shape=(H, W)) -> Selection:
    """A plus-shaped hard selection around the subject's box."""
    mask = np.zeros(rgba_shape, dtype=bool)
    mask[1:11, 2:12] = True
    mask[1, 2] = mask[1, 11] = mask[10, 2] = mask[10, 11] = False
    return Selection.from_mask(Rect(0, 0, W, H), mask)


def test_a_hard_selection_narrows_writes_and_moves_the_ring_to_its_boundary():
    """Outside the selection is green, which the image border holds and
    the selection's boundary does not, so only magenta inside is removed."""
    rgba = _sprite()
    outside = np.ones((H, W), dtype=bool)
    outside[1:11, 2:12] = False
    rgba[outside, :3] = (0, 200, 0)
    for selection in (Selection.from_rect(Rect(2, 1, 10, 10)), _lasso()):
        document = _rgba_document(rgba)
        document.selection = selection
        inside = selection.to_mask(document.size)
        assert _apply(document, ERASE)
        after = document.layers[0].pixels
        np.testing.assert_array_equal(after[~inside], rgba[~inside])
        removed = after[..., 3] == 0
        np.testing.assert_array_equal(removed, inside & ~_box_mask())


def test_edges_greys_only_under_a_shaped_selection():
    operation = RemoveBackgroundOperation()
    document = _rgba_document()
    assert operation.option_state("edges", document).enabled
    document.selection = Selection.from_rect(Rect(1, 1, 9, 9))
    assert operation.option_state("edges", document).enabled
    document.selection = _lasso()
    state = operation.option_state("edges", document)
    assert not state.enabled and state.reason == rb.EDGES_SHAPED_REASON


def _feather() -> Selection:
    coverage = np.zeros((H, W), dtype=np.uint8)
    coverage[:, :] = 40
    coverage[:, 7:] = 200
    coverage[:, 12:] = 255
    coverage[0, 0] = 0
    return Selection.from_coverage(Rect(0, 0, W, H), coverage)


def test_a_feathered_selection_erases_every_covered_pixel_by_its_coverage():
    from daubed.core.stamp import blend_through

    document = _rgba_document()
    selection = _feather()
    document.selection = selection
    before = document.layers[0].pixels.copy()
    assert _apply(document, ERASE)
    after = document.layers[0].pixels
    coverage = selection.filled_coverage_window(document.rect)
    background = ~_box_mask() & (coverage > 0)
    erased = before.copy()
    erased[..., 3] = 0
    expected = blend_through(before, erased, coverage)
    np.testing.assert_array_equal(after[background], expected[background])
    np.testing.assert_array_equal(after[~background], before[~background])
    # Partial coverage leaves partial alpha, so the fade is real.
    assert set(np.unique(after[..., 3][background])) > {0}


def _faint_feather() -> Selection:
    """Coverage 1 on the left half, too faint to move an alpha of 100."""
    coverage = np.full((H, W), 255, dtype=np.uint8)
    coverage[:, : W // 2] = 1
    return Selection.from_coverage(Rect(0, 0, W, H), coverage)


def _faint_document(selection) -> Document:
    rgba = _sprite()
    rgba[..., 3] = np.where(_box_mask(), 255, 100)
    document = _rgba_document(rgba)
    document.selection = selection
    return document


def test_a_feather_too_faint_to_move_a_pixel_writes_and_records_only_what_moves():
    document = _faint_document(_faint_feather())
    before = document.layers[0].pixels.copy()
    assert _apply(document, ERASE)
    after = document.layers[0].pixels
    right = np.zeros((H, W), dtype=bool)
    right[:, W // 2:] = True
    np.testing.assert_array_equal(after[~right], before[~right])
    assert (after[..., 3][right & ~_box_mask()] == 0).all()
    document.history.undo(document)
    np.testing.assert_array_equal(document.layers[0].pixels, before)
    # Faint everywhere: nothing moves, so nothing is recorded.
    coverage = np.ones((H, W), dtype=np.uint8)
    document = _faint_document(Selection.from_coverage(Rect(0, 0, W, H), coverage))
    assert not _apply(document, ERASE)
    assert not document.history.undo_items()
    np.testing.assert_array_equal(document.layers[0].pixels, before)


def test_an_erase_over_two_indexed_layers_appends_one_entry_in_one_step():
    from daubed.ops.over_layers import apply_over_layers

    document = _opaque_indexed_document(16, depth=4)
    document.layers.append(Layer(pixels=document.layers[0].pixels.copy(), name="L1"))
    document.validate()
    before = [layer.pixels.copy() for layer in document.layers]
    outcome = apply_over_layers(RemoveBackgroundOperation(), document, [0, 1], ERASE,
                                describe=lambda changed: f"Remove Background ({changed})")
    assert outcome.changed == 2
    assert len(document.history.undo_items()) == 1
    assert len(document.palette) == 17 and document.save_bit_depth == 8
    for layer, original in zip(document.layers, before):
        _assert_appended_layer(layer.pixels, original)
    document.validate()
    document.history.undo(document)
    assert len(document.palette) == 16 and document.save_bit_depth == 4
    for layer, original in zip(document.layers, before):
        np.testing.assert_array_equal(layer.pixels, original)
    document.validate()


def _assert_appended_layer(pixels, original):
    background = ~_box_mask()
    assert (pixels[background] == 16).all()
    np.testing.assert_array_equal(pixels[~background], original[~background])


def test_the_select_outputs_match_the_erase_and_keep_the_feather():
    for selection in (None, Selection.from_rect(Rect(1, 1, 12, 10)), _lasso(), _feather()):
        erased = _rgba_document()
        erased.selection = selection
        _apply(erased, ERASE)
        removed = erased.layers[0].pixels[..., 3] < 255
        allowed = (np.ones((H, W), bool) if selection is None
                   else selection.filled_coverage_window(erased.rect) > 0)
        coverage = (np.full((H, W), 255, np.uint8) if selection is None
                    else selection.filled_coverage_window(erased.rect))
        for values, region in ((BACKGROUND, removed), (SUBJECT, allowed & ~removed)):
            document = _rgba_document()
            document.selection = selection
            assert _apply(document, values), (selection, values)
            got = document.selection.filled_coverage_window(document.rect)
            np.testing.assert_array_equal(got, np.where(region, coverage, 0), err_msg=str(values))
            np.testing.assert_array_equal(document.layers[0].pixels, _sprite())


# ----------------------------------------------------------------------
# Preview, progress and cancel
# ----------------------------------------------------------------------


def _preview_cases():
    plain = _rgba_document()
    lassoed = _rgba_document()
    lassoed.selection = _lasso()
    feathered = _rgba_document()
    feathered.selection = _feather()
    return [
        ("truecolour", plain), ("lasso", lassoed), ("feather", feathered),
        ("faint feather", _faint_document(_faint_feather())),
        ("indexed", _indexed_document()), ("appended", _opaque_indexed_document(16, depth=4)),
    ]


def test_the_preview_equals_apply_byte_for_byte_over_odd_rects():
    rects = [Rect(0, 0, W, H), Rect(1, 2, 5, 3), Rect(3, 1, 1, 7), Rect(9, 8, 5, 4),
             Rect(13, 0, 1, 12)]
    failures = []
    for name, document in _preview_cases():
        for values in (ERASE, BACKGROUND, SUBJECT):
            render = RemoveBackgroundOperation().preview_window(values, document)
            shown = [render(rect) for rect in rects]
            applied = Document(size=document.size, kind=document.kind,
                               layers=[layer.clone_content() for layer in document.layers],
                               palette=document.palette, active_index=document.active_index,
                               save_bit_depth=document.save_bit_depth)
            applied.selection = document.selection
            _apply(applied, ERASE)
            pixels = applied.layers[applied.active_index].pixels
            for rect, picture in zip(rects, shown):
                if not np.array_equal(picture, pixels[rect.slices()]):
                    failures.append((name, values["output"], rect))
    assert failures == []


def test_an_appended_entry_previews_transparent_through_the_old_palette():
    from daubed.core.preview import preview_for, previewed_indices

    document = _opaque_indexed_document(16, depth=4)
    spec = preview_for(RemoveBackgroundOperation(), ERASE, document)
    indices, palette = previewed_indices(document, spec, document.rect)
    assert (indices[~_box_mask()] == 16).all()
    assert not palette.opaque_lut[16]


def _phase_of(note):
    # By note, not by fraction: a phase's last report and the next one's first are equal.
    return {
        "Sampling the edge": 0, "Matching colours": 1, "Building colour table": 1,
        "Finding runs": 2, "Linking rows": 2, "Joining regions": 2,
        "Marking background": 3, "Erasing": 4,
    }[note]


def test_one_bar_rises_through_every_phase_each_reporting_more_than_once():
    for document, values, phases in (
        (_rgba_document(), ERASE, 5), (_indexed_document(), ERASE, 5),
        (_rgba_document(), SUBJECT, 4),
    ):
        recorder = RecordingProgress()
        _apply(document, values, recorder)
        fractions = [done / total for done, total, _note in recorder.calls]
        assert fractions == sorted(fractions)
        seen = [_phase_of(note) for _done, _total, note in recorder.calls]
        assert seen == sorted(seen)
        counts = np.bincount(seen, minlength=phases)
        assert len(counts) == phases and (counts >= 2).all(), counts


def test_a_cancel_at_any_report_leaves_everything_untouched():
    """Pixels, palette, selection, depth, history and redo, for every report
    of an erase (both kinds, the appended entry among them) and a Select."""
    failures = []
    for build, values in (
        (_rgba_document, ERASE),
        (lambda: _opaque_indexed_document(16, depth=4), ERASE),
        (_rgba_document, SUBJECT),
    ):
        recorder = RecordingProgress()
        _apply(build(), values, recorder)
        for n in range(1, len(recorder.calls) + 1):
            document = build()
            commands.set_selection(document, Selection.from_rect(Rect(1, 1, 3, 3)))
            document.history.undo(document)
            before = _state(document)
            try:
                _apply(document, values, CancelAfter(n))
            except Cancelled:
                pass
            else:
                failures.append((values["output"], n, "not cancelled"))
                continue
            try:
                _assert_same(_state(document), before)
            except AssertionError:
                failures.append((values["output"], n))
    assert failures == []


def test_no_visible_edge_finds_nothing_and_records_nothing():
    rgba = _sprite()
    for rows, cols in ((0, slice(None)), (H - 1, slice(None)), (slice(None), 0),
                       (slice(None), W - 1)):
        rgba[rows, cols, 3] = 0
    document = _rgba_document(rgba)
    before = _state(document)
    assert not _apply(document, ERASE)
    for values in (BACKGROUND, SUBJECT):
        with pytest.raises(RegionEmpty):
            _apply(document, values)
    _assert_same(_state(document), before)


def test_a_subject_with_nothing_left_raises_region_empty():
    document = _rgba_document(np.full((H, W, 4), 255, dtype=np.uint8))
    with pytest.raises(RegionEmpty) as raised:
        _apply(document, SUBJECT)
    assert "Remove Background" in raised.value.reason
    assert document.selection is None and not document.history.undo_items()


# ----------------------------------------------------------------------
# Write scope, macros
# ----------------------------------------------------------------------


def test_the_select_outputs_write_no_layer_so_a_lock_greys_only_the_erase():
    document = _rgba_document(layers=2)
    document.layers[1].locked = True
    operation = RemoveBackgroundOperation()
    assert operation.can_open(document).enabled
    assert not operation.can_run(document, ERASE).enabled
    for values in (BACKGROUND, SUBJECT):
        assert operation.can_run(document, values).enabled
        assert operation.written_layers(document, values) == ()
        assert not runs_per_layer(operation, document, values)
    unlocked = _rgba_document(layers=2)
    assert runs_per_layer(operation, unlocked, ERASE)


def _macro(*steps):
    steps = tuple(MacroStep(name, values) for name, values in steps)
    return Macro(name="m", title="M", steps=steps)


def test_a_select_output_counts_as_a_selection_for_a_later_step():
    """Smart Fill refuses with nothing selected; after Select subject the
    check simulates a selection, as it does for a region command."""
    document = _rgba_document()
    assert check(_macro(("smart_fill", {})), document) != ""
    assert check(_macro(("remove_background", SUBJECT), ("smart_fill", {})), document) == ""
    assert check(_macro(("remove_background", ERASE), ("smart_fill", {})), document) != ""


def test_an_empty_select_stops_a_replay_and_rolls_back_the_steps_before_it():
    rgba = _sprite()
    rgba[0, :, 3] = rgba[-1, :, 3] = rgba[:, 0, 3] = rgba[:, -1, 3] = 0
    document = _rgba_document(rgba)
    before = _state(document)
    outcome = replay(
        _macro(("invert", {}), ("remove_background", SUBJECT), ("invert", {})), document
    )
    assert not outcome.completed and outcome.refused_at == 1
    assert "nothing selected" in outcome.reason
    _assert_same(_state(document), before)


# Control: reverted by making macro replay refuse an undeclared key; this goes red.
def test_a_step_recorded_with_the_withdrawn_soft_edge_options_replays_hard():
    recorded = dict(ERASE, soft_edge=0, clean_colours=False)
    expected, document = _rgba_document(), _rgba_document()
    replay(_macro(("remove_background", ERASE)), expected)
    outcome = replay(_macro(("remove_background", recorded)), document)
    assert outcome.completed and outcome.applied == 1
    assert np.array_equal(document.layers[0].pixels, expected.layers[0].pixels)
    assert not np.array_equal(document.layers[0].pixels, _sprite())


def test_a_replay_of_a_select_output_is_one_step_and_undoes_in_one():
    document = _rgba_document()
    outcome = replay(_macro(("remove_background", BACKGROUND)), document)
    assert outcome.completed and outcome.applied == 1
    assert len(document.history.undo_items()) == 1
    document.history.undo(document)
    assert document.selection is None
    document.history.redo(document)
    assert np.array_equal(document.selection.to_mask(document.size), ~_box_mask())


# ----------------------------------------------------------------------
# The dialog and the window
# ----------------------------------------------------------------------


def test_the_dialog_greys_each_option_with_its_reason(qapp):
    from daubed.ui.operation_dialog import OperationDialog

    document = _rgba_document()
    document.selection = _lasso()
    operation = RemoveBackgroundOperation()
    dialog = OperationDialog(operation, document, None, preview=lambda spec: None)
    try:
        fields = {name: field for name, (_option, field) in dialog._resettable.items()}
        assert set(fields) == {"output", "tolerance", "edges", "enclosed", "enclosed_min"}
        assert {o.name for o in operation.options_schema()} == set(fields)
        assert not fields["edges"].isEnabled()
        assert not fields["enclosed_min"].isEnabled()
        assert rb.ENCLOSED_MIN_REASON in fields["enclosed_min"].toolTip()
        assert rb.EDGES_SHAPED_REASON in fields["edges"].toolTip()
        enclosed = fields["enclosed"]
        enclosed.setCurrentIndex(enclosed.findData("remove"))
        assert fields["enclosed_min"].isEnabled()
    finally:
        dialog.deleteLater()


def _adopt(window, document):
    window._adopt_document(document, None, append=True)
    return window.document


def test_the_menu_row_opens_on_a_locked_layer_and_a_select_output_runs(window):
    document = _adopt(window, _rgba_document())
    window.toggle_layer_lock()
    assert document.layers[0].locked
    window._update_operation_actions()
    action = window._operation_actions["remove_background"]
    assert action.isEnabled()
    assert not window._apply_operation("remove_background", ERASE)
    assert window._apply_operation("remove_background", SUBJECT)
    assert np.array_equal(document.selection.to_mask(document.size), _box_mask())
    window.undo()
    assert document.selection is None
    window.redo()
    assert document.selection is not None
    np.testing.assert_array_equal(document.layers[0].pixels, _sprite())


def test_an_empty_select_says_why_in_the_status_bar_and_records_nothing(window):
    document = _adopt(window, _rgba_document(np.full((H, W, 4), 255, dtype=np.uint8)))
    recorder = window.macro_recorder
    window.start_macro_recording()
    assert not window._apply_operation("remove_background", SUBJECT)
    assert "Remove Background left nothing selected" in window.status_message
    assert not document.history.undo_items()
    assert recorder.steps == ()


def test_a_floating_piece_lands_before_a_select_output(window):
    document = _adopt(window, _rgba_document())
    commands.set_selection(document, Selection.from_rect(Rect(1, 1, 11, 9)))
    window._after_selection_change()
    window.select_tool("move")
    canvas = window.canvas
    context, tool = canvas.tool_context(), canvas.tool
    canvas._stroking = True
    tool.on_press(context, 5, 5)
    tool.on_move(context, 6, 6)
    canvas._stroking = False
    tool.on_release(context, 6, 6)
    moved = document.selection
    assert canvas.tool_is_live
    count = len(document.history.undo_items())
    assert window._apply_operation("remove_background", BACKGROUND)
    assert not canvas.tool_is_live
    # The land, then the selection: two steps, as Deselect over a floating piece takes.
    assert len(document.history.undo_items()) == count + 2
    # Found inside the landed piece's selection, one pixel on from where it was lifted.
    landed = moved.translated(1, 1)
    assert document.selection != landed
    assert document.selection.bounds.intersect(landed.bounds) == document.selection.bounds


def test_a_select_refreshes_the_selection_only_and_is_recorded(window, monkeypatch):
    document = _adopt(window, _rgba_document())
    calls = []
    monkeypatch.setattr(window, "_after_selection_change", lambda: calls.append("selection"))
    monkeypatch.setattr(window, "_after_history_change", lambda *a, **k: calls.append("history"))
    window.start_macro_recording()
    assert window._apply_operation("remove_background", SUBJECT)
    assert calls == ["selection"]
    (step,) = window.macro_recorder.steps
    assert step.values["output"] == OUTPUT_SELECT_SUBJECT
    calls.clear()
    commands.set_selection(document, None)
    assert window._apply_operation("remove_background", ERASE)
    assert calls == ["history"]


def test_repeat_last_effect_repeats_a_select_output(window):
    document = _adopt(window, _rgba_document())
    assert window._apply_operation("remove_background", SUBJECT)
    commands.set_selection(document, None)
    window._after_selection_change()
    window.repeat_last_effect()
    assert np.array_equal(document.selection.to_mask(document.size), _box_mask())
