"""`ops/over_layers.py`: one operation run over several selected layers.

Headless. The window's wiring is tested elsewhere; this pins the runner's
contract: one undo step, all-or-nothing pixels on cancel or error, a redo
stack kept when nothing was pushed, a whole refusal, and the active layer put
back.
"""

from __future__ import annotations

import numpy as np
import pytest
from ops_fixtures import RowFillOperation, indexed_doc

from daubed.core.document import Document
from daubed.core.geometry import Size
from daubed.core.history.group import GroupItem
from daubed.core.layer import Layer, PixelKind
from daubed.core.progress import (
    CancelAfter,
    Cancelled,
    ProgressSpan,
    RecordingProgress,
)
from daubed.ops import OPERATIONS
from daubed.ops.base import Operation
from daubed.ops.blur import BlurOperation
from daubed.ops.frame_hue_shift import HueShiftPerFrameOperation
from daubed.ops.invert import InvertOperation
from daubed.ops.over_layers import (
    LayersOutcome,
    apply_over_layers,
    layers_refusal,
    runs_per_layer,
)
from daubed.ops.provenance import extract

W, H = 10, 8
BLUR = {"radius": 2}


def _describe(changed: int) -> str:
    return f"Blur ({changed} layers)"


def _content(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    pixels = rng.integers(0, 256, size=(H, W, 4), dtype=np.uint8)
    pixels[:, :, 3] = 255
    return pixels


def _three_layers(*, empty=()) -> Document:
    """Three truecolour layers with different content, the middle one active
    so a run that never restored it would end on the top member instead.
    Layers named in `empty` are fully transparent, which Blur leaves alone."""
    layers = []
    for index in range(3):
        pixels = np.zeros((H, W, 4), np.uint8) if index in empty else _content(index + 1)
        layers.append(Layer(pixels=pixels, name=f"L{index}"))
    return Document(size=Size(W, H), kind=PixelKind.RGBA8, layers=layers, active_index=1)


def _pixels(document) -> list[np.ndarray]:
    return [layer.pixels.copy() for layer in document.layers]


def _assert_pixels(document, expected) -> None:
    for layer, pixels in zip(document.layers, expected, strict=True):
        assert np.array_equal(layer.pixels, pixels), layer.name


def _with_redo(document) -> None:
    """Leave one item on the redo stack: Invert the bottom layer, then undo."""
    document.active_index = 0
    assert InvertOperation().apply(document, {})
    document.history.undo(document)
    document.active_index = 1
    assert document.history.can_redo


def _run(document, operation=None, members=(0, 1, 2), values=BLUR, **kwargs):
    return apply_over_layers(
        operation or BlurOperation(), document, members, values, describe=_describe, **kwargs
    )


# ----------------------------------------------------------------------
# one undo step
# ----------------------------------------------------------------------


def test_blur_over_three_members_is_one_undo_step_and_keeps_the_active_layer():
    document = _three_layers()
    before = _pixels(document)
    active = document.active_layer.uid

    outcome = _run(document)

    assert outcome == LayersOutcome(changed=3, no_ops=0)
    items = document.history.undo_items()
    assert len(items) == 1 and isinstance(items[0], GroupItem)
    assert items[0].description == "Blur (3 layers)"
    assert document.active_index == 1 and document.active_layer.uid == active
    after = _pixels(document)
    for old, new in zip(before, after, strict=True):
        assert not np.array_equal(old, new)

    document.history.undo(document)
    _assert_pixels(document, before)
    document.history.redo(document)
    _assert_pixels(document, after)


def test_two_changed_members_of_three_label_the_step_with_two():
    document = _three_layers(empty={2})
    outcome = _run(document)
    assert outcome == LayersOutcome(changed=2, no_ops=1)
    (item,) = document.history.undo_items()
    assert isinstance(item, GroupItem) and item.description == "Blur (2 layers)"


def test_one_changed_member_leaves_the_operations_own_item():
    document = _three_layers(empty={0, 2})
    outcome = _run(document)
    assert outcome == LayersOutcome(changed=1, no_ops=2)
    (item,) = document.history.undo_items()
    assert not isinstance(item, GroupItem)
    assert item.description == "Gaussian Blur"


def test_extract_reads_a_three_member_run_as_one_step():
    document = _three_layers()
    _run(document)
    steps = extract(document.history)
    assert len(steps) == 1
    assert steps[0].transferable and steps[0].provenance.step.operation == "blur"


# ----------------------------------------------------------------------
# refused whole
# ----------------------------------------------------------------------


def test_a_locked_member_refuses_with_its_name_top_first_and_pushes_nothing():
    document = _three_layers()
    document.layers[0].locked = True
    document.layers[2].locked = True
    before = _pixels(document)
    assert layers_refusal(BlurOperation(), document, [0, 1, 2], BLUR) == "L2 is locked."
    assert layers_refusal(BlurOperation(), document, [0, 1], BLUR) == "L0 is locked."
    assert layers_refusal(BlurOperation(), document, [1], BLUR) == ""

    with pytest.raises(ValueError, match="L2 is locked."):
        _run(document)
    assert document.history.undo_items() == ()
    _assert_pixels(document, before)
    assert document.active_index == 1


def test_asking_about_members_never_moves_the_live_document():
    document = _three_layers()
    document.layers[2].visible = False
    assert layers_refusal(BlurOperation(), document, [0, 2], BLUR) == "L2 is hidden."
    assert document.active_index == 1


# ----------------------------------------------------------------------
# cancel and error
# ----------------------------------------------------------------------


def test_a_cancel_before_member_two_rolls_back_and_clears_redo():
    document = _three_layers()
    _with_redo(document)
    before = _pixels(document)

    progress = CancelAfter(2)
    with pytest.raises(Cancelled):
        _run(document, progress=progress)

    assert progress.calls == [(0, 3, "Layer 1 of 3"), (1, 3, "Layer 2 of 3")]
    _assert_pixels(document, before)
    assert document.history.undo_items() == ()
    assert not document.history.can_redo, "the first push already cleared redo"
    assert document.active_index == 1


def test_a_cancel_before_member_one_keeps_the_redo_stack():
    document = _three_layers()
    _with_redo(document)
    redo = document.history.redo_items()
    before = _pixels(document)

    with pytest.raises(Cancelled):
        _run(document, progress=CancelAfter(1))

    _assert_pixels(document, before)
    assert document.history.redo_items() == redo


class _CancelInsideMember:
    """Cancels on the first report from inside member `member` (0-based),
    told apart from the runner's own by its span total."""

    def __init__(self, member: int, count: int) -> None:
        self.member = member
        self.count = count
        self.calls: list[tuple[int, int, str]] = []

    def report(self, done: int, total: int, note: str = "") -> None:
        self.calls.append((done, total, note))
        rows = total // self.count
        if total != self.count and done > self.member * rows:
            raise Cancelled


def test_a_long_running_operation_cancelled_inside_member_two_rolls_back_member_one():
    document = _three_layers()
    before = _pixels(document)
    progress = _CancelInsideMember(member=1, count=3)

    with pytest.raises(Cancelled):
        _run(document, RowFillOperation(), values={}, progress=progress)

    assert progress.calls[-1] == (H + 1, 3 * H, "Layer 2 of 3")
    _assert_pixels(document, before)
    assert document.history.undo_items() == ()
    assert document.active_index == 1


class _RaisesOnSecond(Operation):
    name = "raises_on_second"
    title = "Raises"
    status_tip = "Fills, then fails on the second layer."

    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    def apply(self, document, values) -> bool:
        self.calls += 1
        if self.calls == 2:
            raise RuntimeError("member two failed")
        return RowFillOperation().apply(document, values, RecordingProgress())


def test_an_exception_inside_member_two_rolls_back_member_one_and_propagates():
    document = _three_layers()
    before = _pixels(document)
    with pytest.raises(RuntimeError, match="member two failed"):
        _run(document, _RaisesOnSecond(), values={})
    _assert_pixels(document, before)
    assert document.history.undo_items() == ()
    assert document.active_index == 1


# ----------------------------------------------------------------------
# which operations run per layer
# ----------------------------------------------------------------------


def test_invert_on_an_indexed_image_is_not_per_layer():
    """A palette edit already reaches every layer; twice would cancel out."""
    document = indexed_doc()
    document.layers = [Layer(pixels=document.layers[0].pixels.copy(), name=f"L{i}") for i in (0, 1)]
    assert not runs_per_layer(InvertOperation(), document, {})
    assert runs_per_layer(InvertOperation(), _three_layers(), {})


def test_hue_shift_per_frame_is_not_per_layer_even_when_it_writes_the_active_layer():
    document = _three_layers()
    document.layers = document.layers[:2]
    document.active_index = 1
    operation = HueShiftPerFrameOperation()
    assert operation.written_layers(document, operation.options) == (document.layers[1],)
    assert not runs_per_layer(operation, document)


class _WritesEveryLayer(Operation):
    """An addon that writes every layer but leaves `per_layer` at its default."""

    name = "writes_every_layer"
    title = "Writes Every Layer"
    status_tip = "Writes all layers."

    def written_layers(self, document, values):
        return tuple(document.layers)

    def apply(self, document, values) -> bool:
        return False


def test_an_operation_writing_more_than_the_active_layer_is_not_per_layer():
    """Run once per member, it would rewrite every layer N times."""
    assert not runs_per_layer(_WritesEveryLayer(), _three_layers(), {})


def test_a_builtin_overriding_written_layers_declares_per_layer_itself():
    for name, cls in OPERATIONS.items():
        for klass in cls.__mro__:
            if klass is Operation:
                break
            if "written_layers" in vars(klass):
                assert "per_layer" in vars(klass), f"{name}: {klass.__name__}"
    assert {name for name, cls in OPERATIONS.items() if not cls.per_layer} == {
        "frame_gradient_map",
        "frame_hue_shift",
        "frame_jitter",
    }


# ----------------------------------------------------------------------
# ProgressSpan
# ----------------------------------------------------------------------


def test_a_progress_span_maps_three_members_onto_one_range():
    recorded = RecordingProgress()
    for index in range(3):
        span = ProgressSpan(recorded, index, 3)
        for done in range(5):
            span.report(done, 4, "row")
    fractions = [done / total for done, total, _note in recorded.calls]
    assert fractions == sorted(fractions)
    assert fractions[0] == 0 and fractions[-1] == 1
    assert {total for _done, total, _note in recorded.calls} == {12}
    assert recorded.calls[5] == (4, 12, "Layer 2 of 3: row")


def test_a_progress_span_passes_cancelled_through():
    span = ProgressSpan(CancelAfter(1), 1, 3)
    with pytest.raises(Cancelled):
        span.report(0, 4)
