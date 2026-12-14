"""Smart Fill says why nothing was filled: `source_refusal`, the refusal
`apply` raises, and what the window, a macro replay, a script and the
parameter dialog each do with it.

`source_refusal` decides up front, over a window around the selection, what
`inpaint` would otherwise find out only by raising `NoSourcePatch`; the two
share `source_candidates`, so the one place they can drift is that window.
"""

from __future__ import annotations

import numpy as np
import pytest
from PyQt5.QtWidgets import QDialogButtonBox

from daubed.core.document import Document
from daubed.core.geometry import Rect, Size
from daubed.core.inpaint import NoSourcePatch, inpaint
from daubed.core.layer import Layer, PixelKind
from daubed.core.progress import NULL_PROGRESS
from daubed.core.selection import Selection
from daubed.ops import smart_fill as smart_fill_module
from daubed.ops.base import OperationRefused
from daubed.ops.macro import Macro, MacroStep, replay
from daubed.ops.smart_fill import (
    RAN_OUT_REASON,
    SAMPLE_AROUND,
    SAMPLE_FROM_CHOICES,
    SAMPLE_LAYER,
    SAMPLE_SIDES,
    SmartFillOperation,
    no_source_reason,
    sample_band,
    smaller_than_patch_reason,
    source_refusal,
    too_large_reason,
)
from daubed.ui.operation_dialog import OperationDialog

#: Under Sides the comb's two full-width rows leave no 3x3 patch level with
#: it, while above and below it there is room.
REFUSING = {"sample_from": SAMPLE_SIDES, "patch_size": 3}
SIDES_REASON = no_source_reason(SAMPLE_SIDES, 3, True, True)


@pytest.fixture(autouse=True)
def _fresh_cache():
    smart_fill_module._refusal_cache.clear()
    yield
    smart_fill_module._refusal_cache.clear()


def _pixels(h: int, w: int) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w]
    phase = (yy % 3) * 4 + (xx % 4)
    pixels = np.empty((h, w, 4), dtype=np.uint8)
    pixels[..., 0] = phase * 20
    pixels[..., 1] = 255 - phase * 15
    pixels[..., 2] = (phase * 97) % 256
    pixels[..., 3] = 255
    return pixels


def _document(mask: np.ndarray, layers: int = 1) -> Document:
    h, w = mask.shape
    stack = [Layer(pixels=_pixels(h, w), name=f"L{i}") for i in range(layers)]
    document = Document(size=Size(w, h), kind=PixelKind.RGBA8, layers=stack)
    document.selection = Selection.from_mask(Rect(0, 0, w, h), mask)
    return document


def _comb(layers: int = 1) -> Document:
    """Rows 15 and 17 of a 30x30 image, less column 0: a shaped selection."""
    mask = np.zeros((30, 30), dtype=bool)
    mask[[15, 17], 1:] = True
    return _document(mask, layers)


def _state(document):
    return [layer.pixels.tobytes() for layer in document.layers], len(document.history.undo_items())


class _PastTheChecks(Exception):
    pass


class _StopAtFirstReport:
    def report(self, done, total, note=""):
        raise _PastTheChecks


def _inpaint_refuses(document, values) -> bool:
    """Whether `inpaint`, set up as Smart Fill sets it up, raises
    `NoSourcePatch` before filling anything. Searches every candidate, so the
    mid-fill radius case cannot answer for it."""
    hole = document.selection.to_mask(document.size)
    rect = document.selection.bounds.intersect(document.rect)
    sample_from = values["sample_from"]
    sample = None
    if sample_from != SAMPLE_LAYER:
        sample = sample_band(hole, rect, values["sample_area"], sample_from)
    work = document.layers[0].pixels.copy()
    try:
        inpaint(work, hole, ~hole, patch_size=values["patch_size"], search_radius=None,
                progress=_StopAtFirstReport(), sample=sample)
    except NoSourcePatch:
        return True
    except _PastTheChecks:
        return False
    return False


def _random_mask(rng, h: int, w: int) -> np.ndarray:
    mask = np.zeros((h, w), dtype=bool)
    y0, x0 = int(rng.integers(0, h)), int(rng.integers(0, w))
    y1, x1 = int(rng.integers(y0 + 1, h + 1)), int(rng.integers(x0 + 1, w + 1))
    shape = rng.integers(0, 4)
    mask[y0:y1, x0:x1] = True
    if shape == 1 and y1 - y0 > 2 and x1 - x0 > 2:  # ring
        mask[y0 + 1 : y1 - 1, x0 + 1 : x1 - 1] = False
    elif shape == 2:  # stripes
        mask[y0:y1:2] = False
        mask[y0:y1, :x0] = mask[y0:y1, x1:] = False
    elif shape == 3:  # an L
        mask[y0:y1, x0:x1] = False
        mask[y0:y1, x0 : x0 + max(1, (x1 - x0) // 3)] = True
        mask[y1 - max(1, (y1 - y0) // 3) : y1, x0:x1] = True
    return mask


def _cases():
    rng = np.random.default_rng(486)
    choices = [key for key, _label in SAMPLE_FROM_CHOICES]
    while True:
        h, w = int(rng.integers(6, 41)), int(rng.integers(6, 41))
        mask = _random_mask(rng, h, w)
        if not mask.any() or mask.all():
            continue
        values = {
            "sample_from": choices[int(rng.integers(len(choices)))],
            "patch_size": int(rng.integers(1, 8)) * 2 + 1,
            "sample_area": int(rng.integers(1, 21)),
        }
        yield mask, values


# Control: reverted by growing `source_refusal`'s window by Sample area alone,
# not Sample area plus one patch; this goes red.
def test_the_up_front_refusal_agrees_with_the_fill_itself():
    """Seeded shapes (rects, rings, stripes, an L, edge-touching included) over
    every Sample from: refused exactly when the fill would raise before writing."""
    disagreements, refused, cases = [], 0, _cases()
    for _ in range(1500):
        mask, values = next(cases)
        document = _document(mask)
        smart_fill_module._refusal_cache.clear()
        expected = _inpaint_refuses(document, values)
        answer = source_refusal(document, values)
        refused += bool(answer)
        if bool(answer) != expected:
            disagreements.append((mask.shape, np.argwhere(mask)[[0, -1]].tolist(), values))
    assert disagreements == []
    assert 100 < refused < 1400, "the cases should exercise both answers"


@pytest.mark.parametrize("edge", ["top", "bottom", "left", "right"])
def test_a_hole_touching_a_canvas_edge_agrees_too(edge):
    mask = np.zeros((24, 24), dtype=bool)
    mask[{"top": np.s_[0:6, 8:16], "bottom": np.s_[18:24, 8:16],
          "left": np.s_[8:16, 0:6], "right": np.s_[8:16, 18:24]}[edge]] = True
    mask[10, 10] = mask[13, 13] = True
    for sample_from, _label in SAMPLE_FROM_CHOICES:
        for patch_size in (3, 9, 15):
            for area in (1, 4, 12):
                values = {"sample_from": sample_from, "patch_size": patch_size, "sample_area": area}
                document = _document(mask)
                smart_fill_module._refusal_cache.clear()
                refused = bool(source_refusal(document, values))
                assert refused == _inpaint_refuses(document, values), values


# ----------------------------------------------------------------------
# Wording
# ----------------------------------------------------------------------


def test_the_whole_layer_suggestion_appears_only_when_whole_layer_has_a_patch():
    document = _comb()
    sides = source_refusal(document, REFUSING)
    assert sides == SIDES_REASON
    assert "another Sample from" in sides
    assert source_refusal(document, {**REFUSING, "sample_from": SAMPLE_LAYER}) == ""

    tight = np.ones((9, 9), dtype=bool)
    tight[0, :] = tight[:, 0] = tight[-1, :] = tight[:, -1] = False
    tight[0, 4] = True
    around = source_refusal(_document(tight), {"sample_from": SAMPLE_AROUND, "patch_size": 7})
    assert around == no_source_reason(SAMPLE_AROUND, 7, False, False)
    assert "Whole layer" not in around


def test_each_suggestion_appears_only_when_it_could_help():
    """`elsewhere`: a patch fits somewhere outside the selection, so a wider
    band or another Sample from helps. `whole_layer`: Whole layer also reaches
    it. A smaller patch is offered unless it is already the smallest."""
    table = [
        (SAMPLE_SIDES, 3, True, False, ["larger Sample area", "another Sample from"], ["Patch"]),
        (SAMPLE_SIDES, 9, False, False, ["smaller Patch size"], ["Sample area", "Sample from."]),
        (SAMPLE_AROUND, 9, True, True, ["larger Sample area", "smaller Patch", "Whole layer"], []),
        (SAMPLE_AROUND, 9, True, False, ["larger Sample area", "smaller Patch"], ["Whole layer"]),
        (SAMPLE_AROUND, 3, False, False, [], ["Try"]),
        (SAMPLE_LAYER, 3, False, False, [], ["Try"]),
    ]
    wrong = []
    for sample_from, patch, elsewhere, whole, present, absent in table:
        text = no_source_reason(sample_from, patch, elsewhere, whole)
        if not all(p in text for p in present) or any(a in text for a in absent):
            wrong.append((sample_from, patch, elsewhere, whole, text))
    assert wrong == []


def test_a_selection_too_wide_for_whole_layer_still_suggests_the_bands():
    """Past the radius cap Whole layer cannot reach, but All around can fill,
    so Sides suggests a wider band and another Sample from, not Whole layer."""
    mask = np.zeros((200, 1200), dtype=bool)
    mask[[100, 102], 1:] = True
    document = _document(mask)
    sides = source_refusal(document, {"sample_from": SAMPLE_SIDES, "patch_size": 3})
    assert sides == no_source_reason(SAMPLE_SIDES, 3, True, False)
    assert "another Sample from" in sides and "Patch size" not in sides
    assert source_refusal(document, {"sample_from": SAMPLE_AROUND, "patch_size": 3}) == ""


def _fill_refuses(document, values) -> bool:
    render = smart_fill_module.smart_fill_render(
        document, values, _StopAtFirstReport(), swallow=False
    )
    try:
        render(document.rect)
    except NoSourcePatch:
        return True
    except _PastTheChecks:
        return False
    return False


@pytest.mark.parametrize("shape", ["feathered", "overhanging"])
def test_feathered_and_overhanging_selections_agree_with_the_fill(shape):
    from tests.ops_fixtures import half_feathered_selection

    for sample_from, _label in SAMPLE_FROM_CHOICES:
        for patch_size in (3, 7, 11):
            for area in (1, 3, 9):
                document = _document(np.zeros((24, 24), dtype=bool))
                if shape == "feathered":
                    document.selection = half_feathered_selection(Rect(2, 6, 20, 9))
                else:
                    document.selection = Selection.from_rect(Rect(-5, 7, 34, 6))
                values = {"sample_from": sample_from, "patch_size": patch_size, "sample_area": area}
                smart_fill_module._refusal_cache.clear()
                refused = bool(source_refusal(document, values))
                assert refused == _fill_refuses(document, values), values


def test_an_image_smaller_than_one_patch_says_so():
    mask = np.zeros((5, 5), dtype=bool)
    mask[2, 2] = True
    assert source_refusal(_document(mask), {"patch_size": 7}) == smaller_than_patch_reason(7)


def test_whole_layer_past_the_radius_cap_refuses_at_the_dialog_patch_size():
    """The stored patch size fits under the cap, so `availability` passes;
    the dialog's larger one does not."""
    mask = np.zeros((20, 1100), dtype=bool)
    mask[5:15, 10:1010] = True
    document = _document(mask)
    operation = SmartFillOperation()
    operation.set_option("sample_from", SAMPLE_LAYER)
    operation.set_option("patch_size", 9)
    assert operation.availability(document).enabled
    values = {"sample_from": SAMPLE_LAYER, "patch_size": 15}
    assert source_refusal(document, values) == too_large_reason(15)


# ----------------------------------------------------------------------
# apply
# ----------------------------------------------------------------------


def test_apply_refuses_with_the_sides_sentence_and_touches_nothing():
    document = _comb()
    before = _state(document)
    with pytest.raises(OperationRefused) as refused:
        SmartFillOperation().apply(document, REFUSING, NULL_PROGRESS)
    assert refused.value.reason == SIDES_REASON
    assert _state(document) == before


# Control: reverted by dropping the `except NoSourcePatch` in `apply`; this goes red.
def test_a_fill_that_runs_out_partway_refuses_with_the_ran_out_sentence(monkeypatch):
    def runs_out(*_args, **_kwargs):
        raise NoSourcePatch("no source patch within 4 of (1, 1)")

    monkeypatch.setattr(smart_fill_module, "inpaint", runs_out)
    document = _comb()
    before = _state(document)
    with pytest.raises(OperationRefused) as refused:
        SmartFillOperation().apply(document, {"sample_from": SAMPLE_LAYER, "patch_size": 3},
                                   NULL_PROGRESS)
    assert refused.value.reason == RAN_OUT_REASON
    assert _state(document) == before


def test_a_seed_edit_does_not_recompute_the_refusal(monkeypatch):
    calls = []
    real = smart_fill_module.source_candidates

    def counted(*args):
        calls.append(1)
        return real(*args)

    monkeypatch.setattr(smart_fill_module, "source_candidates", counted)
    document = _comb()
    source_refusal(document, REFUSING)
    first = len(calls)
    assert first
    for seed in (2, 3):
        source_refusal(document, {**REFUSING, "seed": seed, "variation": 40})
    assert len(calls) == first
    source_refusal(document, {**REFUSING, "sample_area": 3})
    assert len(calls) > first


# ----------------------------------------------------------------------
# The window, a macro replay and a script
# ----------------------------------------------------------------------


def _adopt(window, document):
    window._adopt_document(document, None, append=True)
    return window.document


# Control: reverted by removing `_apply_operation`'s `OperationRefused` arm; this goes red.
def test_a_menu_run_says_why_and_records_no_step(window):
    document = _adopt(window, _comb())
    before = _state(document)
    window.start_macro_recording()
    assert not window._apply_operation("smart_fill", dict(REFUSING))
    assert SIDES_REASON == window.status_message
    assert window.macro_recorder.steps == ()
    assert window._last_effect is None
    assert _state(document) == before


# Control: reverted by removing `_apply_operation_over_layers`'s arm; this goes red.
def test_a_run_over_two_layers_says_why_and_puts_both_back(window):
    document = _adopt(window, _comb(layers=2))
    before = _state(document)
    window.start_macro_recording()
    assert not window._apply_operation_over_layers("smart_fill", dict(REFUSING), [0, 1])
    assert window.status_message == SIDES_REASON
    assert window.macro_recorder.steps == ()
    assert _state(document) == before


def test_a_replay_stops_on_the_refusal_and_rolls_back_the_step_before():
    document = _comb()
    before = _state(document)
    steps = (MacroStep("invert", {}), MacroStep("smart_fill", dict(REFUSING)))
    outcome = replay(Macro(name="m", title="M", steps=steps), document)
    assert not outcome.completed and outcome.refused_at == 1
    # The generic arm would also roll back, but says "failed".
    assert outcome.reason.endswith(": " + SIDES_REASON)
    assert "failed" not in outcome.reason
    assert _state(document) == before


def test_a_script_gets_a_script_error_carrying_the_reason():
    from tests.test_scripting import _ctx, _run

    document = _comb()
    outcome = _run(
        """
        try:
            daub.run_operation("smart_fill", sample_from="sides", patch_size=3)
        except daub.ScriptError as error:
            print(error)
        """,
        _ctx(document),
    )
    assert outcome.ok
    assert SIDES_REASON in outcome.output


# ----------------------------------------------------------------------
# The parameter dialog
# ----------------------------------------------------------------------


def _dialog(document, **kwargs):
    operation = SmartFillOperation()
    for name, value in REFUSING.items():
        operation.set_option(name, value)
    box = OperationDialog(operation, document, None, preview=lambda _spec: None, **kwargs)
    ok = box.findChild(QDialogButtonBox).button(QDialogButtonBox.Ok)
    return box, ok


def test_the_dialog_says_why_greys_ok_and_clears_on_a_working_choice(qapp):
    box, ok = _dialog(_comb(), applies=True)
    assert box.values_refusal_label.isVisibleTo(box)
    assert box.values_refusal_label.text() == SIDES_REASON
    assert not ok.isEnabled()
    assert box.preview_box is not None

    box._set_value("sample_from", SAMPLE_LAYER)
    assert not box.values_refusal_label.isVisibleTo(box)
    assert ok.isEnabled()

    box._set_value("sample_from", SAMPLE_SIDES)
    assert not ok.isEnabled()
    box._restore_defaults()
    assert not box.values_refusal_label.isVisibleTo(box)
    assert ok.isEnabled()
    box.deleteLater()


# Control: reverted by dropping the `applies` guard in `_refresh_refusal`; this goes red.
def test_a_dialog_not_applying_to_this_image_asks_nothing(qapp):
    box, ok = _dialog(_comb())
    assert not box.values_refusal_label.isVisibleTo(box)
    assert ok.isEnabled()
    box.deleteLater()


# Control: reverted by dropping the window's `extra["applies"]`, or its
# `one_image` condition; this goes red.
def test_the_window_asks_only_for_a_menu_run_on_one_image(window):
    document = _adopt(window, _comb())
    operation = window._operation("smart_fill")
    for name, value in REFUSING.items():
        operation.set_option(name, value)
    shown = {}
    for case, kwargs in {
        "menu": {"applies": True},
        "several images": {"applies": True, "one_image": False},
        "macro editor": {},
    }.items():
        box = window.operation_dialog(operation, document, window, preview=lambda _spec: None,
                                      **kwargs)
        ok = box.findChild(QDialogButtonBox).button(QDialogButtonBox.Ok)
        shown[case] = (box.values_refusal_label.isVisibleTo(box), ok.isEnabled())
        box.deleteLater()
    assert shown == {
        "menu": (True, False), "several images": (False, True), "macro editor": (False, True),
    }
