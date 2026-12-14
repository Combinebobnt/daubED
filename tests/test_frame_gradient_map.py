"""Gradient Map per Frame: `daubed/ops/frame_gradient_map.py`."""

from __future__ import annotations

import numpy as np
import pytest

from daubed.core.document import Document
from daubed.core.frames import TOO_FEW_FRAMES_REASON
from daubed.core.geometry import Rect, Size
from daubed.core.gradient_map import (
    ALPHA_KEEP,
    CHANNEL_LUMA,
    Placement,
    gradient_lookup,
    lookup_rgba_transform,
    position_map,
)
from daubed.core.history.snapshot import MultiSnapshotItem
from daubed.core.layer import Layer, PixelKind
from daubed.core.preview import WindowPreview, preview_for, previewed_window
from daubed.core.selection import Selection
from daubed.ops.frame_gradient_map import (
    CYCLE_BACKWARDS,
    CYCLE_FORWARDS,
    CYCLE_OFF,
    FRAME_PALETTE_REASON,
    GradientMapPerFrameOperation,
    frame_shift,
)
from daubed.ops.gradient_map import GradientMapOperation
from daubed.ops.macro import Macro, MacroStep, replay
from tests.ops_fixtures import adversarial_palette, half_feathered_selection

W, H = 16, 12

#: Colours and alpha that differ all along the ramp, so a wrong offset shows.
STOPS = (
    (0, (10, 0, 90, 255)),
    (90, (240, 30, 0, 200)),
    (170, (255, 220, 40, 90)),
    (255, (10, 200, 120, 255)),
)
OPAQUE_STOPS = tuple((place, colour[:3]) for place, colour in STOPS)


def frames_rgba(count: int, hidden: tuple[int, ...] = ()) -> Document:
    """`count` RGBA layers of random colour, partial alpha included, with the
    layers at `hidden` hidden."""
    rng = np.random.default_rng(31)
    layers = []
    for index in range(count):
        pixels = rng.integers(0, 256, size=(H, W, 4), dtype=np.uint8)
        layers.append(Layer(pixels=pixels, name=f"F{index}", visible=index not in hidden))
    return Document(size=Size(W, H), kind=PixelKind.RGBA8, layers=layers)


def frames_indexed(count: int) -> Document:
    rng = np.random.default_rng(6)
    palette = adversarial_palette()
    layers = [
        Layer(pixels=rng.integers(0, len(palette), size=(H, W), dtype=np.uint8), name=f"F{i}")
        for i in range(count)
    ]
    return Document(size=Size(W, H), kind=PixelKind.INDEX8, layers=layers, palette=palette)


def originals(doc: Document) -> list[np.ndarray]:
    return [layer.pixels.copy() for layer in doc.layers]


def run(doc: Document, **values) -> bool:
    return GradientMapPerFrameOperation().apply(doc, {"gradient": OPAQUE_STOPS, **values})


def stepped(step: int, **values) -> dict:
    return {"cycle": CYCLE_OFF, "frame_step": step, **values}


def as_gradient_map(pixels: np.ndarray, selection, values: dict) -> np.ndarray:
    """What Gradient Map itself makes of `pixels` as a one-layer document."""
    doc = Document(
        size=Size(W, H), kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels.copy(), name="One")]
    )
    doc.selection = selection
    GradientMapOperation().apply(doc, values)
    return doc.layers[0].pixels


def looked_up(pixels: np.ndarray, offset: float, stops=OPAQUE_STOPS) -> np.ndarray:
    placement = Placement(offset=offset)
    lookup = gradient_lookup(stops, placement=placement)
    return lookup_rgba_transform(lookup, CHANNEL_LUMA, ALPHA_KEEP, 100)(pixels)


@pytest.mark.parametrize(
    "extra",
    [
        {},
        {"channel": "hue"},
        {"channel": "alpha"},
        {"alpha": "gradient"},
        {"alpha": "multiply"},
        {"steps": "dither", "step_count": 5},
        {"steps": "flat", "step_count": 5},
        {"repeat": 3, "mirror": True},
        {"mix": 40},
        {"wrap": False},
        {"selection": "hard"},
        {"selection": "feathered"},
    ],
    ids=lambda extra: "-".join(str(value) for value in extra.values()) or "plain",
)
@pytest.mark.parametrize("step", [30, -17, 0])
def test_every_frame_is_gradient_map_at_its_own_offset(extra, step):
    """The oracle: a frame's bytes are Gradient Map's own, at `offset + i *
    step`, however the other options read. Control: `_at_frame` returning
    `effective` unchanged."""
    selections = {
        "hard": Selection.from_rect(Rect(2, 1, 9, 7)),
        "feathered": half_feathered_selection(Rect(2, 1, 12, 8)),
    }
    extra = dict(extra)
    selection = selections.get(extra.pop("selection", None))
    doc = frames_rgba(4)
    doc.selection = selection
    before = originals(doc)
    values = {"gradient": STOPS, "offset": 7, **extra}

    assert GradientMapPerFrameOperation().apply(doc, stepped(step, **values)) is True
    for position, (layer, original) in enumerate(zip(doc.layers, before)):
        expected = as_gradient_map(
            original, selection, {**values, "offset": 7 + position * step}
        )
        np.testing.assert_array_equal(layer.pixels, expected)


def test_alpha_is_left_alone_at_keep():
    doc = frames_rgba(3)
    before = originals(doc)
    run(doc)
    for layer, original in zip(doc.layers, before):
        np.testing.assert_array_equal(layer.pixels[:, :, 3], original[:, :, 3])


def test_offsets_past_what_gradient_map_can_hold_still_run():
    """Gradient Map's own option clamps at 255, so the oracle above cannot
    reach these frames."""
    doc = frames_rgba(4)
    before = originals(doc)
    run(doc, **stepped(40, offset=200))
    for position, (layer, original) in enumerate(zip(doc.layers, before)):
        np.testing.assert_array_equal(layer.pixels, looked_up(original, 200 + position * 40))


@pytest.mark.parametrize("count", [3, 7, 8, 49])
@pytest.mark.parametrize(
    ("cycle", "sign"), [(CYCLE_FORWARDS, 1), (CYCLE_BACKWARDS, -1)], ids=["forwards", "backwards"]
)
def test_full_cycle_steps_by_the_period_over_the_frame_count(count, cycle, sign):
    doc = frames_rgba(count)
    before = originals(doc)
    assert run(doc, cycle=cycle, frame_step=7) is True
    for position, (layer, original) in enumerate(zip(doc.layers, before)):
        np.testing.assert_array_equal(
            layer.pixels, looked_up(original, sign * position * 256 / count)
        )


def test_full_cycle_is_the_default():
    doc = frames_rgba(3)
    before = originals(doc)
    run(doc)
    np.testing.assert_array_equal(doc.layers[1].pixels, looked_up(before[1], 256 / 3))


@pytest.mark.parametrize("count", [3, 7, 8, 49])
@pytest.mark.parametrize("cycle", [CYCLE_FORWARDS, CYCLE_BACKWARDS])
@pytest.mark.parametrize(
    "layout",
    [{}, {"repeat": 2, "mirror": True}, {"repeat": 4}],
    ids=["one", "repeat_2_mirror", "repeat_4"],
)
def test_the_frame_after_the_last_closes_the_loop_exactly(count, cycle, layout):
    """n=49 catches dividing first. Control: `CYCLE_PERIOD = 255.0`."""
    operation = GradientMapPerFrameOperation()
    effective = operation._effective({"cycle": cycle}, None)
    past_the_end = operation._at_frame(effective, count, count)
    assert position_map(
        Placement(offset=past_the_end["offset"], **layout)
    ).tobytes() == position_map(Placement(**layout)).tobytes()


def test_the_cycle_and_the_step_shift_by_what_their_names_say():
    assert frame_shift({"cycle": CYCLE_FORWARDS, "frame_step": 5}, 3, 8) == 96.0
    assert frame_shift({"cycle": CYCLE_BACKWARDS, "frame_step": 5}, 3, 8) == -96.0
    assert frame_shift({"cycle": CYCLE_OFF, "frame_step": 5}, 3, 8) == 15.0


def test_no_frames_at_all_does_not_divide_by_zero():
    doc = frames_rgba(2, hidden=(0, 1))
    assert GradientMapPerFrameOperation().stops_histogram("gradient", {}, doc, {}) is not None


def test_a_stored_wrap_off_is_ignored_while_cycling():
    """Control: drop the wrap coercion from `_effective`."""
    wrapped, stored_off = frames_rgba(4), frames_rgba(4)
    run(wrapped, wrap=True)
    run(stored_off, wrap=False)
    for mine, theirs in zip(stored_off.layers, wrapped.layers):
        np.testing.assert_array_equal(mine.pixels, theirs.pixels)


def test_wrap_off_holds_at_the_ramps_end_once_the_cycle_is_off():
    doc = frames_rgba(3)
    plain = doc.layers[2].pixels.copy()
    run(doc, **stepped(255, wrap=False))
    end = np.array(OPAQUE_STOPS[-1][1], dtype=np.uint8)
    np.testing.assert_array_equal(doc.layers[2].pixels[:, :, :3], np.full((H, W, 3), end))
    np.testing.assert_array_equal(doc.layers[2].pixels[:, :, 3], plain[:, :, 3])


def test_hidden_layers_are_neither_written_nor_counted():
    doc = frames_rgba(5, hidden=(1,))
    before = originals(doc)
    run(doc)
    np.testing.assert_array_equal(doc.layers[1].pixels, before[1])
    # Four frames, so a quarter of the period each; layer 4 is frame 3.
    np.testing.assert_array_equal(doc.layers[0].pixels, looked_up(before[0], 0))
    np.testing.assert_array_equal(doc.layers[4].pixels, looked_up(before[4], 192))


def test_frame_zero_is_written_and_a_zero_step_still_maps():
    doc = frames_rgba(3)
    before = originals(doc)
    assert run(doc, **stepped(0)) is True
    for layer, original in zip(doc.layers, before):
        np.testing.assert_array_equal(layer.pixels, looked_up(original, 0))
        assert not np.array_equal(layer.pixels, original)


def test_one_undo_restores_every_frame_and_redo_reapplies():
    doc = frames_rgba(4)
    before = originals(doc)
    run(doc)
    after = originals(doc)
    assert len(doc.history.undo_items()) == 1
    assert isinstance(doc.history.undo_items()[-1], MultiSnapshotItem)
    doc.history.undo(doc)
    for layer, original in zip(doc.layers, before):
        np.testing.assert_array_equal(layer.pixels, original)
    doc.history.redo(doc)
    for layer, done in zip(doc.layers, after):
        np.testing.assert_array_equal(layer.pixels, done)


def test_mix_0_records_nothing():
    doc = frames_rgba(3)
    assert run(doc, mix=0) is False
    assert not doc.history.can_undo


def test_a_run_that_changes_nothing_records_nothing():
    doc = frames_rgba(3)
    for layer in doc.layers:
        layer.pixels[:, :, 1] = layer.pixels[:, :, 0]
        layer.pixels[:, :, 2] = layer.pixels[:, :, 0]
    values = {"gradient": ((0, (0, 0, 0)), (255, (255, 255, 255)))}
    assert run(doc, **stepped(0, **values)) is False
    assert not doc.history.can_undo


def test_an_indexed_document_is_refused_with_the_palette_reason():
    doc = frames_indexed(3)
    availability = GradientMapPerFrameOperation().availability(doc)
    assert (availability.enabled, availability.reason) == (False, FRAME_PALETTE_REASON)
    before = originals(doc)
    palette = doc.palette
    assert run(doc) is False
    assert doc.palette is palette
    for layer, original in zip(doc.layers, before):
        np.testing.assert_array_equal(layer.pixels, original)
    assert not doc.history.can_undo


def test_fewer_than_two_frames_is_refused():
    doc = frames_rgba(2, hidden=(0,))
    availability = GradientMapPerFrameOperation().availability(doc)
    assert availability == type(availability)(False, TOO_FEW_FRAMES_REASON)
    assert run(doc) is False


@pytest.mark.parametrize("locked", [0, 2])
def test_a_locked_frame_refuses_by_name_and_changes_nothing(locked):
    """Frame 0 included, which this operation writes and Hue Shift per Frame
    does not."""
    doc = frames_rgba(3)
    doc.layers[locked].locked = True
    doc.active_index = 1
    before = originals(doc)
    availability = GradientMapPerFrameOperation().can_run(doc, {})
    assert availability == type(availability)(False, f"F{locked} is locked.")
    assert run(doc) is False
    for layer, original in zip(doc.layers, before):
        np.testing.assert_array_equal(layer.pixels, original)


def test_a_locked_hidden_layer_is_not_a_frame_so_does_not_refuse():
    doc = frames_rgba(4, hidden=(1,))
    doc.layers[1].locked = True
    assert GradientMapPerFrameOperation().can_run(doc).enabled is True
    assert run(doc) is True


def test_a_macro_replays_it_exactly():
    by_hand = frames_rgba(4, hidden=(2,))
    run(by_hand, cycle=CYCLE_BACKWARDS)
    replayed = frames_rgba(4, hidden=(2,))
    step = MacroStep(
        "frame_gradient_map", {"gradient": OPAQUE_STOPS, "cycle": CYCLE_BACKWARDS}
    )
    outcome = replay(Macro("m", "M", (step,)), replayed)
    assert (outcome.applied, outcome.refused_at) == (1, None)
    for mine, theirs in zip(replayed.layers, by_hand.layers):
        np.testing.assert_array_equal(mine.pixels, theirs.pixels)


def test_a_macro_refuses_it_on_an_indexed_document():
    outcome = replay(Macro("m", "M", (MacroStep("frame_gradient_map", {}),)), frames_indexed(3))
    assert outcome.refused_at == 0
    assert FRAME_PALETTE_REASON in outcome.reason


def test_the_step_and_wrap_stay_live_showing_stored_values_while_cycling():
    operation = GradientMapPerFrameOperation()
    doc = frames_rgba(3)

    step = operation.option_state_at("frame_step", {"cycle": CYCLE_FORWARDS, "frame_step": 9}, doc)
    assert (step.enabled, step.value, step.reason) == (True, 9, "")
    wrap = operation.option_state_at(
        "wrap", {"cycle": CYCLE_BACKWARDS, "wrap": False}, doc
    )
    assert (wrap.enabled, wrap.value, wrap.reason) == (True, False, "")

    off = {"cycle": CYCLE_OFF, "wrap": False, "frame_step": 9}
    assert operation.option_state_at("frame_step", off, doc).enabled is True
    wrap = operation.option_state_at("wrap", off, doc)
    assert (wrap.enabled, wrap.value) == (True, False)


def test_wrap_stays_live_at_offset_zero_with_or_without_a_step():
    operation = GradientMapPerFrameOperation()
    doc = frames_rgba(3)
    moved = {"cycle": CYCLE_OFF, "offset": 0, "frame_step": 4}
    assert operation.option_state_at("wrap", moved, doc).enabled is True

    still = {**moved, "frame_step": 0}
    state = operation.option_state_at("wrap", still, doc)
    assert (state.enabled, state.reason) == (True, "")
    assert operation.option_state_at("wrap", {**still, "offset": 3}, doc).enabled is True


def test_the_dialog_keeps_the_stored_step_and_wrap_live_while_cycling(qapp):
    from daubed.ui.operation_dialog import OperationDialog

    operation = GradientMapPerFrameOperation()
    operation.set_option("wrap", False)
    operation.set_option("frame_step", 9)
    dialog = OperationDialog(operation, frames_rgba(3))
    step = dialog._resettable["frame_step"][1]
    wrap = dialog._resettable["wrap"][1]
    assert step.isEnabled() and step.value() == 9
    assert dialog.reset_buttons["frame_step"].isEnabled()
    assert wrap.isEnabled() and not wrap.isChecked()
    from daubed.ui.dialog_help import option_tooltip

    for name, field in (("frame_step", step), ("wrap", wrap)):
        tip = dialog._resettable[name][0].tip
        assert field.toolTip() == option_tooltip(tip) and field.statusTip() == tip
    assert dialog.tabs.tabText(2) == "Position *"
    step.setValue(-20)
    assert (dialog.values()["frame_step"], dialog.values()["wrap"]) == (-20, False)
    wrap.setChecked(True)
    assert dialog.tabs.tabText(2) == "Position"
    assert operation.option("frame_step") == 9 and operation.option("wrap") is False
    dialog.deleteLater()


def test_the_frames_tab_comes_first_and_the_rest_are_gradient_maps():
    sections = GradientMapPerFrameOperation.dialog_sections
    assert {"cycle", "frame_step"} <= set(sections[0][1])
    assert sections[1:] == GradientMapOperation.dialog_sections


def test_every_tab_stays_whole_once_edits_mark_them(qapp):
    """Five tabs leave no room for the marks, so without the dialog growing a
    scroll arrow would hide one. Control: drop `setUsesScrollButtons`."""
    from daubed.ui.operation_dialog import SECTION_MARK, OperationDialog

    dialog = OperationDialog(GradientMapPerFrameOperation(), frames_rgba(3))
    dialog.show()
    qapp.processEvents()
    fields = {name: entry[1] for name, entry in dialog._resettable.items()}
    fields["cycle"].setCurrentIndex(fields["cycle"].findData(CYCLE_OFF))
    fields["reverse"].setChecked(True)
    fields["offset"].setValue(9)
    fields["mix"].setValue(50)
    qapp.processEvents()

    bar = dialog.tabs.tabBar()
    assert sum(SECTION_MARK in bar.tabText(index) for index in range(bar.count())) == 4
    assert bar.width() >= bar.sizeHint().width()
    dialog.deleteLater()


@pytest.mark.parametrize("step", [1, 3])
@pytest.mark.parametrize("cycle", [CYCLE_FORWARDS, CYCLE_OFF])
@pytest.mark.parametrize(
    ("count", "hidden", "active"),
    [(4, (), 2), (5, (1,), 3)],
    ids=["all_visible", "hidden_below"],
)
def test_the_preview_of_a_frame_is_that_frame_after_apply(step, cycle, count, hidden, active):
    """Counted the way `apply` counts, with a hidden layer below the active
    one too. Control: remove `_active_effective`, which previews frame 0's
    offset on every frame."""
    doc = frames_rgba(count, hidden=hidden)
    doc.active_index = active
    values = {"gradient": STOPS, "cycle": cycle, "frame_step": 21}
    operation = GradientMapPerFrameOperation()

    spec = preview_for(operation, values, doc)
    assert isinstance(spec, WindowPreview) and spec.pointwise
    shown = spec.render(doc.rect, step=step).copy()
    assert operation.apply(doc, values) is True
    np.testing.assert_array_equal(shown, doc.layers[active].pixels[::step, ::step])


def test_the_preview_shows_on_a_non_top_opaque_frame_in_frame_view():
    doc = frames_rgba(3)
    for layer in doc.layers:
        layer.pixels[:, :, 3] = 255
    doc.active_index = 1
    uid = doc.layers[1].uid
    rect = doc.rect
    operation = GradientMapPerFrameOperation()
    values = {"gradient": OPAQUE_STOPS}

    spec = preview_for(operation, values, doc)
    shown = previewed_window(doc, spec, rect, frame=uid)
    untouched = doc.layers[1].pixels.copy()
    assert not np.array_equal(shown, untouched)
    operation.apply(doc, values)
    np.testing.assert_array_equal(shown, doc.layers[1].pixels)


def test_a_hidden_active_layer_previews_nothing():
    doc = frames_rgba(4, hidden=(2,))
    doc.active_index = 2
    assert preview_for(GradientMapPerFrameOperation(), {"gradient": STOPS}, doc) is None


def test_an_indexed_document_gets_no_window_preview():
    operation = GradientMapPerFrameOperation()
    assert operation.preview_window({}, frames_indexed(3)) is None


def test_no_document_gets_no_window_preview():
    assert GradientMapPerFrameOperation().preview_window({}, None) is None


def test_the_stops_histogram_moves_with_the_active_frame():
    """Control: remove `_active_effective`."""
    doc = frames_rgba(4)
    doc.layers[0].pixels[:] = doc.layers[2].pixels
    operation = GradientMapPerFrameOperation()
    values = stepped(50)
    first = operation.stops_histogram("gradient", values, doc, {})
    doc.active_index = 2
    second = operation.stops_histogram("gradient", values, doc, {})
    np.testing.assert_array_equal(second, np.roll(first, 100))
    assert not np.array_equal(first, second)


def test_the_tip_is_its_own_not_gradient_maps():
    assert GradientMapPerFrameOperation.status_tip != GradientMapOperation.status_tip


@pytest.mark.parametrize(
    ("make", "enabled", "tip"),
    [
        (lambda: frames_indexed(3), False, FRAME_PALETTE_REASON),
        (lambda: frames_rgba(2, hidden=(1,)), False, TOO_FEW_FRAMES_REASON),
        (lambda: frames_rgba(2), True, GradientMapPerFrameOperation.status_tip),
    ],
    ids=["indexed", "one_frame", "truecolour"],
)
def test_the_menu_row_greys_with_the_reason(window, make, enabled, tip):
    window._document = make()
    window._update_document_actions()
    action = window._operation_actions["frame_gradient_map"]
    assert action.isEnabled() is enabled
    assert action.statusTip() == tip


def test_running_it_from_the_window_is_one_undo_step(window):
    doc = frames_rgba(3)
    window._adopt_document(doc, None, append=True)
    before = originals(doc)
    assert window._apply_operation("frame_gradient_map", {"gradient": OPAQUE_STOPS})
    assert window._actions["edit-undo"].isEnabled()
    window.undo()
    for layer, original in zip(doc.layers, before):
        np.testing.assert_array_equal(layer.pixels, original)
