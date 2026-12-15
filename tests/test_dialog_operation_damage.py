"""What a dialog operation's run invalidates on the canvas.

A run that recorded exactly one item which claims its rect redraws that rect
alone; anything else redraws the whole canvas. The narrow case matters at
size: a full recomposite of a large layered image costs tens of milliseconds
after every operation, a rect of the selection's size a fraction of one.
"""

from __future__ import annotations

import numpy as np
import pytest

from daubed.core.document import Document
from daubed.core.geometry import Rect, Size
from daubed.core.history import commands
from daubed.core.layer import Layer, PixelKind
from daubed.core.selection import Selection
from daubed.ops.base import MENU_EFFECTS, Operation

SIZE = 48
HOLE = Rect(21, 21, 6, 6)


def _document() -> Document:
    rng = np.random.default_rng(5)
    y, x = np.mgrid[0:SIZE, 0:SIZE]
    pixels = np.stack(
        [x * 255 // SIZE, y * 255 // SIZE, (x + y) * 255 // (2 * SIZE), np.full_like(x, 255)],
        axis=2,
    ).astype(np.int16)
    pixels[:, :, :3] += rng.integers(-20, 21, size=(SIZE, SIZE, 3), dtype=np.int16)
    layer = Layer(pixels=np.clip(pixels, 0, 255).astype(np.uint8))
    doc = Document(size=Size(SIZE, SIZE), kind=PixelKind.RGBA8, layers=[layer])
    doc.selection = Selection.from_rect(HOLE)
    return doc


class _TwoDiffs(Operation):
    """Pushes two pixel diffs in one run, in two different places."""

    name = "two_diffs"
    title = "Two Diffs"
    menu = MENU_EFFECTS

    def apply(self, document, values) -> bool:
        layer = document.layers[0]
        for rect in (Rect(0, 0, 2, 2), Rect(40, 40, 2, 2)):
            region = layer.pixels[rect.slices()]
            original = region.copy()
            region[...] = 9
            layer.touch()
            commands.record_pixel_diff(document, rect, None, original, 0, description="diff")
        return True


class _OneDiff(Operation):
    """Pushes one pixel diff, or with `merge` set replaces the top item with it."""

    name = "one_diff"
    title = "One Diff"
    menu = MENU_EFFECTS
    merge = False

    def apply(self, document, values) -> bool:
        layer = document.layers[0]
        rect = Rect(40, 40, 2, 2) if self.merge else Rect(0, 0, 2, 2)
        region = layer.pixels[rect.slices()]
        original = region.copy()
        region[...] = 9
        layer.touch()
        top = document.history.undo_items()[-1] if self.merge else None
        commands.record_pixel_diff(
            document, rect, None, original, 0, description="diff", merge_into=top
        )
        return True


class _ClaimsChangeRecordsNothing(Operation):
    """Answers changed without pushing an item, so the old top stays on top."""

    name = "records_nothing"
    title = "Records Nothing"
    menu = MENU_EFFECTS

    def apply(self, document, values) -> bool:
        document.layers[0].touch()
        return True


@pytest.fixture
def spied(window, monkeypatch):
    window._adopt_document(_document(), None)
    calls = []
    real = window.canvas.invalidate

    def invalidate(rect=None, accounts_for=None, **kwargs):
        calls.append((rect, accounts_for, kwargs))
        return real(rect, accounts_for, **kwargs)

    monkeypatch.setattr(window.canvas, "invalidate", invalidate)
    return window, calls


def _fill_values(window) -> dict:
    return {**window._operation("smart_fill").options, "sample_area": 16}


def test_a_smart_fill_redraws_only_the_rect_it_claims(spied):
    window, calls = spied
    assert window._apply_operation("smart_fill", _fill_values(window))
    rect, layer, _ = calls[-1]
    assert rect is not None and HOLE.intersect(rect) == rect
    assert layer is window.document.active_layer


def test_a_snapshot_operation_still_redraws_the_whole_canvas(spied):
    window, calls = spied
    blur = window._operation("blur")
    assert window._apply_operation("blur", dict(blur.options))
    assert calls[-1][:2] == (None, None)


def test_two_items_from_one_run_redraw_the_whole_canvas(spied):
    window, calls = spied
    window._operations["two_diffs"] = _TwoDiffs()
    assert window._apply_operation("two_diffs", {})
    assert calls[-1][:2] == (None, None)


def test_a_run_that_replaces_the_top_item_redraws_the_whole_canvas(spied):
    window, calls = spied
    operation = window._operations["one_diff"] = _OneDiff()
    assert window._apply_operation("one_diff", {})
    assert calls[-1][0] == Rect(0, 0, 2, 2)
    operation.merge = True
    assert window._apply_operation("one_diff", {})
    assert calls[-1][:2] == (None, None)


def test_a_run_that_records_nothing_does_not_borrow_the_last_claim(spied):
    window, calls = spied
    assert window._apply_operation("smart_fill", _fill_values(window))
    assert calls[-1][0] is not None
    window._operations["records_nothing"] = _ClaimsChangeRecordsNothing()
    assert window._apply_operation("records_nothing", {})
    assert calls[-1][:2] == (None, None)
