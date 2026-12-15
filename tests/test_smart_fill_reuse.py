"""Smart Fill's OK commits the preview's finished fill instead of filling again.

The default fill takes seconds on a large image, and the dialog's preview has
already run it once; a second run on OK doubled the wait for nothing. The
preview's render is reused only while nothing it was built from has moved,
and every case where something did falls back to a fresh fill whose pixels
equal what a plain apply commits.

Controls, each verified red and then restored:

- `apply` ignoring `prepared` (always a fresh fill): the window's
  count-after-OK test turns red. The count-before-OK assertion in the same
  test is what keeps it from passing because no preview was ever built.
- `reusable_for` skipping the layer revision check: the edited-layer case
  commits the stale fill and turns red.
- `reusable_for` skipping the parameter comparison: the changed-seed case
  turns red.
- `reusable_for` skipping the palette or the active layer identity: the
  replaced-palette or switched-layer case turns red.
- `apply` keeping a stale render alive through the fresh fill: every stale
  case turns red.
- The window handing a render to an `apply` without the keyword: the
  no-keyword test raises `TypeError`.
"""

from __future__ import annotations

import threading
import time
from copy import deepcopy

import numpy as np
import pytest
from PyQt5.QtWidgets import QDialog

import daubed.ops.smart_fill as smart_fill
from daubed.core.geometry import Rect
from daubed.core.palette import Palette
from daubed.core.preview import WindowPreview, preview_for
from daubed.core.progress import NULL_PROGRESS, current_cancel_token
from daubed.core.selection import Selection
from daubed.ops.base import MENU_EFFECTS, PREVIEW_REVEAL, Operation, OperationRefused
from daubed.ops.provenance import apply_tagged
from daubed.ops.smart_fill import SmartFillOperation
from tests.ops_fixtures import half_feathered_selection
from tests.test_dialog_operation_damage import _document as _window_document
from tests.test_preview_kernel_ops import _indexed, _stripe_selection, _truecolour

WAIT = 10.0

#: Patch 5 at nonzero variation, so the seed changes the result.
VALUES = {"patch_size": 5, "variation": 60, "seed": 1}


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


def _document(make, selection=_stripe_selection):
    document = make()
    document.selection = selection()
    return document


def _feathered() -> Selection:
    return half_feathered_selection(Rect(4, 3, 12, 9))


def _finished_render(document, values):
    spec = preview_for(SmartFillOperation(), values, document)
    assert isinstance(spec, WindowPreview)
    spec.render(Rect(0, 0, document.size.w, document.size.h))
    assert spec.render.finished
    return spec.render


def _fresh(document, values) -> np.ndarray:
    """The active layer after a plain apply on a copy of `document`."""
    copy = deepcopy(document)
    SmartFillOperation().apply(copy, values, NULL_PROGRESS)
    return copy.layers[copy.active_index].pixels


@pytest.mark.parametrize(
    "selection", [_stripe_selection, _feathered], ids=["stripe", "feathered"]
)
@pytest.mark.parametrize("make", [_truecolour, _indexed], ids=["truecolour", "indexed"])
def test_apply_commits_a_finished_preview_without_filling_again(make, selection, fill_calls):
    document = _document(make, selection)
    render = _finished_render(document, VALUES)
    expected = _fresh(document, VALUES)
    assert len(fill_calls) == 2

    assert SmartFillOperation().apply(document, VALUES, NULL_PROGRESS, prepared=render)

    assert len(fill_calls) == 2
    np.testing.assert_array_equal(document.layers[document.active_index].pixels, expected)
    assert len(document.history.undo_items()) == 1


def _change_values(document, render):
    return {**VALUES, "seed": 2}


def _edit_layer(document, render):
    layer = document.layers[document.active_index]
    layer.pixels[0, 0] = layer.pixels[0, 0] + 1
    layer.touch()
    return VALUES


def _move_selection(document, render):
    document.selection = Selection.from_rect(Rect(4, 3, 12, 9))
    return VALUES


def _swap_palette(document, render):
    # Equal entries, a new object: identity is what the render checks.
    palette = document.palette
    document.palette = Palette(entries=palette.entries.copy(), trns_length=palette.trns_length)
    return VALUES


def _switch_layer(document, render):
    assert len(document.layers) > 1
    document.active_index = 1 - document.active_index
    return VALUES


#: `(id, make, change)`: each moves one thing the render was built from, and
#: answers the values `apply` then runs with.
STALE = [
    ("values_changed", _truecolour, _change_values),
    ("layer_edited", _truecolour, _edit_layer),
    ("selection_changed", _truecolour, _move_selection),
    ("palette_replaced", _indexed, _swap_palette),
    ("active_layer_changed", _truecolour, _switch_layer),
]


@pytest.mark.parametrize("name, make, change", STALE, ids=[name for name, _, _ in STALE])
def test_a_stale_preview_falls_back_to_a_fresh_fill(name, make, change, fill_calls):
    document = _document(make)
    render = _finished_render(document, VALUES)
    values = change(document, render)
    expected = _fresh(document, values)
    count = len(fill_calls)

    assert SmartFillOperation().apply(document, values, NULL_PROGRESS, prepared=render)

    assert len(fill_calls) == count + 1
    np.testing.assert_array_equal(document.layers[document.active_index].pixels, expected)
    # Its whole-layer result is dropped rather than held through the new fill.
    assert not render.finished


def test_a_preview_built_for_another_document_is_never_reused(fill_calls):
    built_on = _document(_truecolour)
    render = _finished_render(built_on, VALUES)
    document = _document(_truecolour)
    assert not render.reusable_for(document, VALUES)
    assert render.reusable_for(built_on, VALUES)


def test_an_unfinished_preview_is_never_reused(fill_calls):
    document = _document(_truecolour)
    spec = preview_for(SmartFillOperation(), VALUES, document)
    assert not spec.render.finished
    assert not spec.render.reusable_for(document, VALUES)
    assert fill_calls == []


def test_a_revealing_preview_is_never_reused(fill_calls):
    """The dialog's reveal preview shows something other than the commit."""
    document = _document(_truecolour)
    render = _finished_render(document, {**VALUES, PREVIEW_REVEAL: True})
    assert not render.reusable_for(document, VALUES)


def test_a_swallowed_preview_is_never_reused_and_apply_still_refuses(fill_calls):
    """Patch 7 finds no source around the stripe: the preview shows the plain
    layer, and OK must still refuse rather than commit "unchanged"."""
    values = {"patch_size": 7}
    document = _document(_truecolour)
    render = _finished_render(document, values)
    assert render.swallowed
    assert not render.reusable_for(document, values)
    before = document.layers[document.active_index].pixels.copy()
    with pytest.raises(OperationRefused):
        SmartFillOperation().apply(document, values, NULL_PROGRESS, prepared=render)
    np.testing.assert_array_equal(document.layers[document.active_index].pixels, before)


class _Recorder(Operation):
    name = "recorder"
    title = "Recorder"
    menu = MENU_EFFECTS
    long_running = True

    def __init__(self) -> None:
        super().__init__()
        self.calls: list = []

    def apply(self, document, values, progress, **kwargs) -> bool:
        self.calls.append(kwargs)
        return False


class _NoKeyword(Operation):
    name = "no_keyword"
    title = "No Keyword"
    menu = MENU_EFFECTS
    long_running = True

    def apply(self, document, values, progress) -> bool:
        return False


def test_apply_tagged_forwards_prepared_only_when_given():
    """Macro replays, scripts and the multi-layer path call it without one,
    so an operation whose `apply` predates the keyword keeps working."""
    document = _document(_truecolour)
    recorder = _Recorder()
    apply_tagged(recorder, document, {})
    apply_tagged(recorder, document, {}, prepared="render")
    assert recorder.calls == [{}, {"prepared": "render"}]
    assert apply_tagged(_NoKeyword(), document, {}) is False


def _accepting_exec(window, before_ok=None):
    """An `OperationDialog.exec_` that paints the canvas so the pushed spec
    builds, runs `before_ok`, then accepts."""

    def exec_(dialog) -> int:
        document = window._document
        window.canvas._item._preview_image(Rect(0, 0, document.size.w, document.size.h))
        if before_ok is not None:
            before_ok()
        return QDialog.Accepted

    return exec_


def _open(window):
    # Large enough for the stored default patch size to find source.
    document = _window_document()
    window._adopt_document(document, None)
    original = deepcopy(document)
    return document, original


def test_ok_after_a_finished_preview_commits_it_without_filling_again(
    window, fill_calls, monkeypatch
):
    from daubed.ui.operation_dialog import OperationDialog

    document, original = _open(window)
    counts = []
    monkeypatch.setattr(
        OperationDialog, "exec_", _accepting_exec(window, lambda: counts.append(len(fill_calls)))
    )

    window.run_operation("smart_fill")

    # The preview really built before OK, so the count after cannot pass by default.
    assert counts == [1]
    assert len(fill_calls) == 1
    chosen = window._operation("smart_fill").options
    np.testing.assert_array_equal(
        document.layers[document.active_index].pixels, _fresh(original, chosen)
    )
    assert len(document.history.undo_items()) == 1


def test_ok_with_the_preview_off_fills_once_on_ok(window, fill_calls, monkeypatch):
    """No painted preview, nothing to reuse: the commit fills as before."""
    from daubed.ui.operation_dialog import OperationDialog

    document, original = _open(window)
    monkeypatch.setattr(OperationDialog, "exec_", lambda dialog: QDialog.Accepted)

    window.run_operation("smart_fill")

    assert len(fill_calls) == 1
    chosen = window._operation("smart_fill").options
    np.testing.assert_array_equal(
        document.layers[document.active_index].pixels, _fresh(original, chosen)
    )


def test_ok_while_the_preview_still_builds_joins_it_and_fills_fresh(
    window, qapp, monkeypatch
):
    """On the real worker thread: OK cancels the running build, waits for it
    to stop, and the commit runs its own fill rather than a half-built one."""
    from daubed.ui import preview_worker
    from daubed.ui.operation_dialog import OperationDialog

    started = threading.Event()
    calls: list = []
    real = smart_fill.inpaint

    def held(*args, **kwargs):
        token = current_cancel_token()
        calls.append(token is not None)
        if token is not None:
            started.set()
            deadline = time.monotonic() + WAIT
            while not token.cancelled() and time.monotonic() < deadline:
                time.sleep(0.005)
        return real(*args, **kwargs)

    monkeypatch.setattr(smart_fill, "inpaint", held)
    document, original = _open(window)
    window.canvas.set_preview_executor(preview_worker.ThreadedPreviewExecutor())
    monkeypatch.setattr(
        OperationDialog,
        "exec_",
        _accepting_exec(window, lambda: started.wait(WAIT) or pytest.fail("no build started")),
    )

    window.run_operation("smart_fill")

    # One cancelled build on the worker, then one fill on OK outside any token.
    assert calls == [True, False]
    chosen = window._operation("smart_fill").options
    np.testing.assert_array_equal(
        document.layers[document.active_index].pixels, _fresh(original, chosen)
    )


class _NoPreparedFill(SmartFillOperation):
    """Previews through Smart Fill's render, but its `apply` predates `prepared`."""

    name = "no_prepared_fill"
    presets = False

    def apply(self, document, values, progress) -> bool:
        return super().apply(document, values, progress)


def test_an_apply_without_the_keyword_is_never_handed_a_render(window, fill_calls, monkeypatch):
    from daubed.ui.operation_dialog import OperationDialog

    document, original = _open(window)
    operation = _NoPreparedFill()
    window._operations[operation.name] = operation
    monkeypatch.setattr(OperationDialog, "exec_", _accepting_exec(window))

    window.run_operation(operation.name)

    # Previewed once, then filled again on OK, with no TypeError on the way.
    assert len(fill_calls) == 2
    np.testing.assert_array_equal(
        document.layers[document.active_index].pixels,
        _fresh(original, operation.options),
    )
