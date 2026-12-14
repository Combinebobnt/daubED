"""Smart Fill's preview equals its commit, and runs the fill once per spec.

The fill cannot be windowed (each step reads the ones before it), so its
`render(rect)` runs the whole inpaint on the first call and crops that result
for every call after. `apply` commits the same `render` over the selection's
bounds. The fixtures, rects and oracle are the kernel ops' own; the "none"
selection is left out, since Smart Fill fills the selection and previews
nothing without one.

Controls, each verified red and then restored:

- `preview_window` handing the builder a copy of the document whose selection
  is its bounding rectangle, while `apply` keeps the real one: the striped
  selection's cases turn red and the rectangular ones stay green.
- The cache hoisted out of the closure to module level, so every spec shares
  one fill: the per-spec test turns red, since the second seed is answered
  from the first seed's fill.
- The cache removed, so every `render` refills: the run-once test turns red.
- The fill run eagerly when the spec is built: the lazy test turns red.
"""

from __future__ import annotations

import numpy as np
import pytest

import daubed.ops.smart_fill as smart_fill
from daubed.core.geometry import Rect
from daubed.core.preview import WindowPreview, preview_for
from daubed.core.progress import NULL_PROGRESS
from daubed.core.selection import Selection
from daubed.ops.base import OperationRefused
from daubed.ops.smart_fill import SmartFillOperation
from daubed.render.compositor import document_fingerprint
from tests.ops_fixtures import half_feathered_selection
from tests.test_preview_kernel_ops import (
    RECTS,
    SELECTIONS,
    _flatten,
    _indexed,
    _render,
    _stripe_selection,
    _truecolour,
)

#: Smart Fill needs a hole, so only the two selections that make one.
FILL_SELECTIONS = ["rect", "mask"]

#: `(id, values)`, run on both kinds. Patch 5 at nonzero variation makes the
#: seed matter, which the per-spec test relies on.
CASES = [
    ("patch3", {"patch_size": 3}),
    ("patch5_varied", {"patch_size": 5, "variation": 60, "seed": 1}),
    ("whole_layer", {"patch_size": 3, "sample_from": "layer"}),
    (
        "random_top_bottom",
        {"patch_size": 3, "sample_from": "top_bottom", "fill_direction": "random"},
    ),
]

_ALL_CASES = [
    (kind, make, case)
    for kind, make in (("truecolour", _truecolour), ("indexed", _indexed))
    for case in CASES
]
_ALL_IDS = [f"{kind}-{case[0]}" for kind, _, case in _ALL_CASES]


def _apply(document, values) -> bool:
    return SmartFillOperation().apply(document, values, NULL_PROGRESS)


def _spec(make, values, selection_name):
    document = make()
    document.selection = SELECTIONS[selection_name]()
    spec = preview_for(SmartFillOperation(), values, document)
    assert isinstance(spec, WindowPreview)
    return document, spec


def _applied(make, values, selection_name):
    applied = make()
    applied.selection = SELECTIONS[selection_name]()
    # A case whose commit changes nothing would make the equality vacuous.
    assert _apply(applied, values)
    return applied


@pytest.mark.parametrize("rect_name", list(RECTS))
@pytest.mark.parametrize("selection_name", FILL_SELECTIONS)
@pytest.mark.parametrize("kind, make, case", _ALL_CASES, ids=_ALL_IDS)
def test_a_smart_fill_preview_equals_the_commit(kind, make, case, selection_name, rect_name):
    _, values = case
    rect = RECTS[rect_name]
    document, spec = _spec(make, values, selection_name)
    np.testing.assert_array_equal(
        _render(document, spec, rect),
        _flatten(_applied(make, values, selection_name), rect),
    )


@pytest.mark.parametrize("rect_name", list(RECTS))
@pytest.mark.parametrize("selection_name", FILL_SELECTIONS)
@pytest.mark.parametrize("kind, make, case", _ALL_CASES, ids=_ALL_IDS)
def test_a_smart_fill_render_equals_the_committed_layer(
    kind, make, case, selection_name, rect_name
):
    """The layer itself, not only the composite: a truecolour fill copies
    colour under alpha 0, which no composite can show."""
    _, values = case
    rect = RECTS[rect_name]
    _, spec = _spec(make, values, selection_name)
    applied = _applied(make, values, selection_name)
    np.testing.assert_array_equal(
        spec.render(rect), applied.layers[applied.active_index].pixels[rect.slices()]
    )


@pytest.mark.parametrize("kind, make, case", _ALL_CASES, ids=_ALL_IDS)
def test_the_selection_shape_changes_what_smart_fill_renders(kind, make, case):
    """So the striped cases above cannot pass by the mask doing nothing: the
    stripe and its own bounding rectangle fill differently."""
    _, values = case
    whole = RECTS["whole"]
    document, spec = _spec(make, values, "mask")
    boxed = make()
    boxed.selection = Selection.from_rect(document.selection.bounds)
    boxed_spec = preview_for(SmartFillOperation(), values, boxed)
    assert not np.array_equal(spec.render(whole), boxed_spec.render(whole))
    assert not np.array_equal(spec.render(whole), document.layers[document.active_index].pixels)


def test_smart_fill_previews_nothing_without_a_selection():
    assert preview_for(SmartFillOperation(), {}, _truecolour()) is None


@pytest.fixture
def fill_calls(monkeypatch):
    """How many times the inpaint core ran, through the module's own name."""
    calls = []
    real = smart_fill.inpaint

    def counting(*args, **kwargs):
        calls.append(kwargs.get("seed"))
        return real(*args, **kwargs)

    monkeypatch.setattr(smart_fill, "inpaint", counting)
    return calls


def test_building_a_smart_fill_spec_runs_no_fill(fill_calls):
    """The dialog builds one just to decide whether to offer the checkbox."""
    _spec(_truecolour, {"patch_size": 3}, "mask")
    assert fill_calls == []


def test_a_smart_fill_spec_fills_once_however_many_rects_it_renders(fill_calls):
    document, spec = _spec(_truecolour, {"patch_size": 3}, "mask")
    for name in ("whole", "interior", "one_by_one", "outside_selection"):
        spec.render(RECTS[name])
    _render(document, spec, RECTS["straddles_selection"])
    assert len(fill_calls) == 1


def test_each_smart_fill_spec_fills_for_its_own_values(fill_calls):
    """A changed value is a new spec and a new fill, never the old one reused."""
    whole = RECTS["whole"]
    renders = []
    for seed in (1, 2):
        values = {"patch_size": 5, "variation": 60, "seed": seed}
        _, spec = _spec(_truecolour, values, "mask")
        renders.append(spec.render(whole))
        applied = _applied(_truecolour, values, "mask")
        np.testing.assert_array_equal(renders[-1], applied.layers[applied.active_index].pixels)
    assert not np.array_equal(renders[0], renders[1])
    # Two previews and two commits.
    assert fill_calls == [1, 1, 2, 2]


def test_a_smart_fill_render_is_a_copy_its_caller_can_keep():
    """A crop of the cached fill, handed out by view, would let one caller's
    write reach every later render."""
    _, spec = _spec(_truecolour, {"patch_size": 3}, "mask")
    first = spec.render(RECTS["whole"])
    expected = first.copy()
    first[...] = 0
    np.testing.assert_array_equal(spec.render(RECTS["whole"]), expected)


@pytest.mark.parametrize("make", [_truecolour, _indexed], ids=["truecolour", "indexed"])
def test_a_smart_fill_with_no_source_patch_previews_the_plain_layer(make):
    """Patch 7 finds no hole-free 7x7 square around the striped selection.
    The preview answers inside paint, so it shows the plain layer rather than
    raising, and `apply` refuses and changes nothing."""
    values = {"patch_size": 7}
    document, spec = _spec(make, values, "mask")
    np.testing.assert_array_equal(
        spec.render(RECTS["whole"]), document.layers[document.active_index].pixels
    )
    applied = make()
    applied.selection = _stripe_selection()
    before = applied.layers[applied.active_index].pixels.copy()
    with pytest.raises(OperationRefused):
        _apply(applied, values)
    np.testing.assert_array_equal(applied.layers[applied.active_index].pixels, before)


@pytest.mark.parametrize("kind, make, case", _ALL_CASES, ids=_ALL_IDS)
def test_a_smart_fill_preview_touches_nothing(kind, make, case):
    _, values = case
    document = make()
    document.selection = _stripe_selection()
    before_fingerprint = document_fingerprint(document)
    before_pixels = [layer.pixels.copy() for layer in document.layers]
    before_revisions = [layer.revision for layer in document.layers]
    before_undo = len(document.history.undo_items())

    spec = preview_for(SmartFillOperation(), values, document)
    rendered = spec.render(RECTS["interior"])
    _render(document, spec, RECTS["whole"])

    assert not np.shares_memory(rendered, document.layers[document.active_index].pixels)
    assert document_fingerprint(document) == before_fingerprint
    for layer, pixels in zip(document.layers, before_pixels):
        np.testing.assert_array_equal(layer.pixels, pixels)
    assert [layer.revision for layer in document.layers] == before_revisions
    assert len(document.history.undo_items()) == before_undo


def test_opening_the_smart_fill_dialog_pushes_a_spec_but_fills_nothing(qapp, fill_calls):
    """The fill belongs to the spec's render on the preview worker; one run
    while the dialog is being built would block it from opening."""
    from daubed.ui.operation_dialog import OperationDialog

    document = _truecolour()
    document.selection = _stripe_selection()
    operation = SmartFillOperation()
    specs = []
    box = OperationDialog(operation, document, None, preview=specs.append)
    assert box.preview_box is not None
    assert isinstance(specs[-1], WindowPreview)
    assert fill_calls == []
    box.deleteLater()


@pytest.mark.parametrize("rect_name", list(RECTS))
def test_a_feathered_smart_fill_render_equals_the_committed_layer(rect_name):
    """The blend is in the render, not only in the commit. Control: blend in
    `apply` alone and the render shows the hard fill."""
    rect = RECTS[rect_name]
    selection = half_feathered_selection(Rect(4, 3, 12, 9))
    values = {"patch_size": 3}
    document = _truecolour()
    document.selection = selection
    spec = preview_for(SmartFillOperation(), values, document)
    assert isinstance(spec, WindowPreview)
    applied = _truecolour()
    applied.selection = selection
    assert _apply(applied, values)
    np.testing.assert_array_equal(
        spec.render(rect), applied.layers[applied.active_index].pixels[rect.slices()]
    )


def test_a_smart_fill_apply_records_only_the_changed_pixels():
    """The commit now reads the fill over the selection's bounds, so the
    recorded diff must still land at document coordinates: undo restores."""
    document = _truecolour()
    document.selection = _stripe_selection()
    before = document.layers[1].pixels.copy()
    assert _apply(document, {"patch_size": 3})
    after = document.layers[1].pixels.copy()
    changed = (after != before).any(axis=2)
    ys, xs = np.nonzero(changed)
    touched = Rect(int(xs.min()), int(ys.min()), int(np.ptp(xs)) + 1, int(np.ptp(ys)) + 1)
    assert touched.intersect(document.selection.bounds) == touched
    assert len(document.history.undo_items()) == 1
    document.history.undo(document)
    np.testing.assert_array_equal(document.layers[1].pixels, before)
    document.history.redo(document)
    np.testing.assert_array_equal(document.layers[1].pixels, after)
