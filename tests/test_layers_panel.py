"""The Layers dock.

The verification here is deliberately about *sequences*, not about "the dock
exists". The defects this project keeps finding live in multi-call paths
(open, close, reopen; show, hide, show) and in the axis nobody measured, not
in the first call to anything.
"""

import math

import numpy as np
import pytest
from PyQt5.QtCore import QSize, Qt
from PyQt5.QtWidgets import QListWidget

from daubed.core.document import Document, save_flatten
from daubed.core.geometry import Size
from daubed.core.history import commands
from daubed.core.layer import BlendMode, FrameInfo, Layer, PixelKind
from daubed.core.palette import Palette
from daubed.render import layer_thumbnail
from daubed.ui.layers_panel import (
    DEFAULT_THUMBNAIL_BOX,
    LAYERS_PANEL_OBJECT_NAME,
    MAX_THUMBNAIL_BOX,
    MIN_THUMBNAIL_BOX,
    SUPPORTED_BLEND_MODES,
    THUMBNAILS_OFF,
    LayersPanel,
)
from daubed.ui.main_window import UNBUILT_LAYER_ACTIONS


def indexed_document(layers: int = 3) -> Document:
    entries = np.zeros((8, 4), dtype=np.uint8)
    entries[:, 3] = 255
    entries[0, 3] = 0
    entries[1] = (255, 0, 0, 255)
    return Document(
        size=Size(4, 3),
        kind=PixelKind.INDEX8,
        layers=[
            Layer(pixels=np.full((3, 4), n % 3, dtype=np.uint8), name=f"L{n}")
            for n in range(layers)
        ],
        palette=Palette(entries=entries, trns_length=1),
    )


def indexed_document_with_transparent_index(transparent: int | None) -> Document:
    """An indexed document whose transparent index is deliberately **not** 0.

    The other indexed fixture here puts it at 0, which makes a zero-filled
    blank layer accidentally correct. Anything testing what "empty" means on an
    indexed document has to use this one instead, or it passes against a bug.
    """
    entries = np.zeros((8, 4), dtype=np.uint8)
    entries[:, 3] = 255
    for n in range(8):
        entries[n, :3] = (n * 30, 255 - n * 30, 128)
    if transparent is not None:
        entries[transparent, 3] = 0
    palette = Palette(entries=entries, trns_length=8)
    assert palette.transparent_index == transparent
    return Document(
        size=Size(4, 3),
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=np.full((3, 4), 2, dtype=np.uint8), name="Base")],
        palette=palette,
    )


def rgba_document(layers: int = 2) -> Document:
    return Document(
        size=Size(4, 3),
        kind=PixelKind.RGBA8,
        layers=[
            Layer(pixels=np.full((3, 4, 4), 40 * n, dtype=np.uint8), name=f"R{n}")
            for n in range(layers)
        ],
    )


@pytest.fixture
def panel(qapp):
    widget = LayersPanel()
    yield widget
    widget.deleteLater()


def row_labels(panel):
    return [panel.list.item(i).text() for i in range(panel.list.count())]


# ----------------------------------------------------------------------
# Display
# ----------------------------------------------------------------------


def test_the_dock_has_an_object_name(panel):
    """`saveState` matches a restored layout against object names, so this is
    not cosmetic: changing it loses every saved layout silently."""
    assert panel.objectName() == LAYERS_PANEL_OBJECT_NAME


def test_the_list_is_the_reverse_of_the_model_order(panel):
    """The model is bottom-first; every editor shows top-first. The reversal
    lives in the view because the model's order is what the compositor and the
    file format both use."""
    document = indexed_document(3)
    panel.set_document(document)
    assert [layer.name for layer in document.layers] == ["L0", "L1", "L2"]
    assert row_labels(panel) == ["L2", "L1", "L0"]


def test_an_empty_state_says_so(panel):
    panel.set_document(None)
    assert row_labels(panel) == []
    assert "No image open" in panel.note.text()


def test_selecting_a_row_selects_the_matching_model_layer(panel):
    document = indexed_document(3)
    panel.set_document(document)
    panel.list.setCurrentRow(0)  # top of the display is the last model layer
    assert document.active_index == 2
    panel.list.setCurrentRow(2)
    assert document.active_index == 0


@pytest.mark.parametrize("index, row", [(2, 0), (1, 1), (0, 2)])
def test_select_layer_uses_the_reversed_list_row_and_notifies_once(panel, index, row):
    document = rgba_document(3)
    document.active_index = 1 if index == 0 else 0
    panel.set_document(document)
    seen = []
    panel.active_layer_changed.connect(
        lambda: seen.append((document.active_index, panel.list.currentRow()))
    )
    changed = []
    panel.document_changed.connect(lambda: changed.append(True))

    assert panel.select_layer(index) is None

    assert document.active_index == index
    assert panel.list.currentRow() == row
    assert panel.list.currentItem().text() == f"R{index}"
    assert seen == [(index, row)]
    assert changed == []
    assert panel.raise_button.isEnabled() is (index < 2)
    assert panel.lower_button.isEnabled() is (index > 0)
    assert panel.merge_button.isEnabled() is (index > 0)
    assert document.history.undo_items() == ()
    assert document.history.is_clean


@pytest.mark.parametrize("clean", [False, True])
def test_selecting_the_same_layer_preserves_history_redo_revision_and_dirty_state(panel, clean):
    document = rgba_document(3)
    commands.set_layer_field(document, 1, "name", "Renamed")
    commands.set_layer_field(document, 1, "opacity", 0.5)
    document.history.undo(document)
    if clean:
        document.history.mark_clean()
    panel.set_document(document)
    undo, redo = document.history.undo_items(), document.history.redo_items()
    before = document.revision, tuple(layer.revision for layer in document.layers)
    events = []
    panel.active_layer_changed.connect(lambda: events.append("active"))
    panel.document_changed.connect(lambda: events.append("edit"))
    panel.commit_requested.connect(lambda: events.append("tool commit"))

    panel.select_layer(0)
    panel.select_layer(0)

    assert document.active_index == 0
    assert panel.list.currentRow() == 2
    assert events == []
    assert document.history.undo_items() == undo
    assert document.history.redo_items() == redo
    assert document.history.is_clean is clean
    assert (document.revision, tuple(layer.revision for layer in document.layers)) == before


def test_select_layer_with_no_document_is_inert(panel):
    events = []
    panel.active_layer_changed.connect(lambda: events.append("active"))
    panel.document_changed.connect(lambda: events.append("edit"))
    assert panel.select_layer(0) is None
    assert panel.document is None
    assert panel.list.currentRow() == -1
    assert events == []


def test_layer_and_frame_targets_import_without_qt(monkeypatch):
    from tests.test_headless_import import _import_fresh_without_pyqt5

    _import_fresh_without_pyqt5(
        monkeypatch, ["daubed.core.frames", "daubed.core.layer_navigation"]
    )


# ----------------------------------------------------------------------
# Edits
# ----------------------------------------------------------------------


def test_unticking_a_row_hides_that_layer(panel):
    document = indexed_document(3)
    panel.set_document(document)
    panel.list.item(0).setCheckState(Qt.Unchecked)
    assert document.layers[2].visible is False
    assert document.layers[0].visible is True


def test_renaming_a_row_renames_that_layer(panel):
    document = indexed_document(2)
    panel.set_document(document)
    panel.list.item(0).setText("Sky")
    assert document.layers[1].name == "Sky"


def test_an_empty_name_is_refused_rather_than_stored(panel):
    """An unnamed layer is a lost row, not a rename."""
    document = indexed_document(2)
    panel.set_document(document)
    panel.list.item(0).setText("   ")
    assert document.layers[1].name == "L1"
    assert panel.list.item(0).text() == "L1"


def test_reordering_moves_the_layer_and_reverses_correctly(panel):
    """Asserted against the model's bottom-first order, not the display's. A
    panel that got the reversal wrong would still look self-consistent."""
    document = indexed_document(3)
    panel.set_document(document)
    panel.list.setCurrentRow(1)  # display middle == model index 1
    bottom = document.layers[0]

    panel.raise_layer()
    assert [layer.name for layer in document.layers] == ["L0", "L2", "L1"]
    assert document.layers[0] is bottom
    assert row_labels(panel) == ["L1", "L2", "L0"]


def test_the_move_buttons_gate_at_the_ends_of_the_stack(panel):
    document = indexed_document(2)
    panel.set_document(document)
    panel.list.setCurrentRow(0)
    assert panel.raise_button.isEnabled() is False
    assert panel.lower_button.isEnabled() is True
    panel.list.setCurrentRow(1)
    assert panel.raise_button.isEnabled() is True
    assert panel.lower_button.isEnabled() is False


def test_every_mutation_bumps_the_revision(panel):
    """A missed bump leaves the compositor's fingerprint unchanged, so the
    canvas shows stale pixels, worse than a redundant flatten."""
    document = indexed_document(3)
    panel.set_document(document)
    seen = document.revision

    panel.list.item(0).setCheckState(Qt.Unchecked)
    assert document.revision > seen
    seen = document.revision

    panel.list.item(0).setText("Renamed")
    assert document.revision > seen
    seen = document.revision

    panel.list.setCurrentRow(1)
    panel.raise_layer()
    assert document.revision > seen


def test_a_change_notifies_the_window(panel):
    document = indexed_document(2)
    panel.set_document(document)
    fired = []
    panel.document_changed.connect(lambda: fired.append(True))
    panel.list.item(0).setCheckState(Qt.Unchecked)
    assert fired


# ----------------------------------------------------------------------
# What an indexed document does not allow
# ----------------------------------------------------------------------


def test_opacity_and_blend_are_disabled_on_an_indexed_document(panel):
    """The quiet failure this prevents: an indexed image ignores layer opacity
    when compositing but *refuses to save* with one set, so a live slider would
    change nothing on screen and render the file unsaveable much later."""
    panel.set_document(indexed_document())
    assert panel.opacity.isEnabled() is False
    assert panel.blend.isEnabled() is False
    assert panel.note.text()
    assert "does not blend" in panel.note.toolTip()


def test_opacity_and_blend_are_enabled_on_a_truecolour_document(panel):
    panel.set_document(rgba_document())
    assert panel.opacity.isEnabled() is True
    assert panel.blend.isEnabled() is True


# ----------------------------------------------------------------------
# The opacity slider: one undo step per drag
# ----------------------------------------------------------------------


def _drag(panel, values, release=True):
    """Press the handle, move it through `values`, and let go, the way Qt
    reports a mouse drag: pressed, a valueChanged per step, released."""
    panel.opacity.setSliderDown(True)
    assert panel.opacity.isSliderDown()
    for value in values:
        panel.opacity.setValue(value)
    if release:
        panel.opacity.setSliderDown(False)


# Control: reverted by passing merge_into=None from the panel; the 20-step drag
# then records 20 items, red.
def test_a_twenty_step_drag_is_one_undo_step_that_restores_the_start(panel):
    document = rgba_document()
    panel.set_document(document)
    emitted = []
    panel.document_changed.connect(lambda: emitted.append(1))

    _drag(panel, range(99, 79, -1))

    items = document.history.undo_items()
    assert len(items) == 1
    assert (items[0].old, items[0].new) == (1.0, 0.8)
    assert items[0].description == "Layer Opacity"
    assert len(emitted) == 20  # every tick still reaches the canvas
    document.history.undo(document)
    assert document.active_layer.opacity == 1.0


def test_a_drag_back_to_where_it_started_leaves_no_undo_step(panel):
    document = rgba_document()
    panel.set_document(document)
    _drag(panel, [90, 70, 100])
    assert document.history.undo_items() == ()
    assert document.active_layer.opacity == 1.0


def test_steps_outside_a_drag_are_one_undo_step_each(panel):
    """Wheel, arrow keys and a groove click never hold the handle down."""
    document = rgba_document()
    panel.set_document(document)
    for value in (90, 80, 70):
        panel.opacity.setValue(value)
    assert len(document.history.undo_items()) == 3


def test_two_drags_are_two_undo_steps(panel):
    document = rgba_document()
    panel.set_document(document)
    _drag(panel, [90, 80])
    _drag(panel, [70, 60])
    assert [(i.old, i.new) for i in document.history.undo_items()] == [
        (1.0, 0.8), (0.8, 0.6)
    ]


def test_a_save_mid_drag_keeps_its_item_and_the_clean_state_truthful(panel):
    """Saving pins the top item; the rest of the drag becomes a second item,
    and dragging back to the saved value then drops it, clean again."""
    document = rgba_document()
    panel.set_document(document)
    _drag(panel, [90, 80], release=False)
    document.history.mark_clean()
    for value in (70, 60):
        panel.opacity.setValue(value)
    assert [(i.old, i.new) for i in document.history.undo_items()] == [
        (1.0, 0.8), (0.8, 0.6)
    ]
    assert not document.history.is_clean

    panel.opacity.setValue(80)
    panel.opacity.setSliderDown(False)
    assert len(document.history.undo_items()) == 1
    assert document.history.is_clean


def _composited_rects(window, act):
    """The rects the canvas recomposites for `act`, after one settling paint."""
    compositor = window.canvas.compositor
    compositor.composite()
    rects = []
    real = compositor._composite_rect

    def recording(rect):
        rects.append(rect)
        real(rect)

    compositor._composite_rect = recording
    act()
    compositor.composite()
    return rects


# Control: reverted by routing the window's FieldDamage branch to a plain
# invalidate(); every case then recomposites the whole canvas, red.
@pytest.mark.parametrize("control", ["opacity", "blend", "visible", "undo"])
def test_the_layer_controls_redraw_only_the_layers_coverage(window, control):
    from daubed.core.geometry import Rect

    block = Rect(40, 70, 24, 16)
    under = np.full((200, 300, 4), 90, dtype=np.uint8)
    top = np.zeros((200, 300, 4), dtype=np.uint8)
    top[block.slices()] = (200, 40, 10, 255)
    document = Document(
        size=Size(300, 200),
        kind=PixelKind.RGBA8,
        layers=[Layer(pixels=under, name="Under"), Layer(pixels=top, name="Top")],
    )
    document.active_index = 1
    window._adopt_document(document, None)
    panel = window.layers_panel

    def act():
        if control == "opacity":
            _drag(panel, [80, 60])
        elif control == "blend":
            panel.blend.setCurrentIndex(panel.blend.findData(BlendMode.MULTIPLY))
        elif control == "visible":
            panel.list.item(0).setCheckState(Qt.Unchecked)
        else:
            window.undo()

    if control == "undo":
        _drag(panel, [50])
    assert _composited_rects(window, act) == [block]


def test_control_enablement_survives_switching_document_kinds(panel):
    """Indexed, truecolour, indexed. A one-way test passes even when the panel
    only ever disables and never re-enables."""
    for document, enabled in (
        (indexed_document(), False),
        (rgba_document(), True),
        (indexed_document(), False),
    ):
        panel.set_document(document)
        assert panel.opacity.isEnabled() is enabled
        assert panel.blend.isEnabled() is enabled


def test_the_blend_vocabulary_is_what_the_compositor_actually_does(panel):
    """**Behavioural, not a comparison against the enum.**

    Asserting `SUPPORTED_BLEND_MODES == list(BlendMode)` would only check the
    panel against a list in the same program, which is what the panel is built
    from: it could not fail. This drives every offered mode through the real
    flatten instead, which is the invariant the module docstring claims: an
    unsupported mode raises inside a Qt paint(), where the traceback goes to
    stderr rather than to anyone's screen.
    """
    document = rgba_document()
    panel.set_document(document)
    # Grouping (see `BLEND_MODE_GROUPS`) inserts separator rows between
    # clusters; a separator's itemData is None and is not an offered mode.
    real_positions = [
        i for i in range(panel.blend.count()) if panel.blend.itemData(i) is not None
    ]
    offered = [panel.blend.itemData(i) for i in real_positions]
    assert offered == list(SUPPORTED_BLEND_MODES)
    assert len(offered) == len(set(offered))

    for position, mode in zip(real_positions, offered):
        panel.blend.setCurrentIndex(position)
        assert document.active_layer.blend_mode is mode
        document.validate()
        save_flatten(document)


def test_every_blend_mode_is_labelled_readably(panel):
    """`.title()` alone gives "Color-Dodge". The hyphen is an enum-value
    detail and has no business on screen."""
    panel.set_document(rgba_document())
    labels = [
        panel.blend.itemText(i)
        for i in range(panel.blend.count())
        if panel.blend.itemData(i) is not None
    ]
    assert "Color Dodge" in labels
    assert "Normal" in labels
    assert not any("-" in label for label in labels)
    assert len(labels) == len(set(labels))


def test_widening_the_blend_vocabulary_did_not_widen_the_dock(panel):
    """A combo's minimum width is its longest item unless told otherwise, so
    twelve modes took this dock from 164px to 214px against a 175px guard:
    the mitigation is `setMinimumContentsLength`, and this pins that it is
    still in place rather than the guard having been relaxed."""
    panel.set_document(rgba_document())
    real_items = sum(
        1 for i in range(panel.blend.count()) if panel.blend.itemData(i) is not None
    )
    assert real_items == len(SUPPORTED_BLEND_MODES) == 12
    assert panel.blend.minimumSizeHint().width() < 90


def test_the_unbuilt_operation_list_is_empty_and_still_drives_this_panel(panel):
    """Same list as the Layers menu, so there is one gate rather than two.

    Nothing is on it now that undo exists. The assertion is kept rather than
    deleted because the seam is the point: whatever goes on the list next has
    to be disabled here without anyone remembering to edit this panel.
    """
    assert UNBUILT_LAYER_ACTIONS == ()
    assert len(panel.unbuilt_buttons) == len(UNBUILT_LAYER_ACTIONS)
    assert all(not button.isEnabled() for button in panel.unbuilt_buttons)


# ----------------------------------------------------------------------
# Add, Duplicate and Delete
# ----------------------------------------------------------------------


def test_duplicate_adds_a_second_layer_with_the_same_content(panel):
    """The only route to a second layer with content in this build (a PNG
    carries one layer and an added one is empty), so it is what makes a blend
    mode visible at all."""
    document = rgba_document(1)
    panel.set_document(document)
    original = document.layers[0]

    panel.duplicate_layer()
    assert len(document.layers) == 2
    copy = document.layers[1]
    assert copy.uid != original.uid
    assert np.array_equal(copy.pixels, original.pixels)
    assert copy.pixels is not original.pixels
    assert len(row_labels(panel)) == 2
    document.validate()


def test_add_puts_a_transparent_layer_on_a_truecolour_document(panel):
    document = rgba_document(1)
    panel.set_document(document)
    before = save_flatten(document)

    panel.add_layer()
    assert len(document.layers) == 2
    assert (document.layers[1].pixels == 0).all()
    # A transparent layer over anything is a no-op on screen, by definition.
    assert np.array_equal(save_flatten(document), before)
    document.validate()


def test_add_fills_an_indexed_layer_with_the_transparent_index_not_zero(panel):
    """**The fixture matters more than the assertion here.**

    Every other indexed fixture in this suite puts the transparent index at 0,
    so a `np.zeros` blank layer is accidentally right and the bug this guards
    against passes silently. This palette's transparent index is 5, so a zero
    fill would paint index 0 over the whole document, and would composite,
    validate and save perfectly happily while doing it.
    """
    document = indexed_document_with_transparent_index(5)
    panel.set_document(document)
    before = save_flatten(document)

    panel.add_layer()
    assert len(document.layers) == 2
    assert (document.layers[1].pixels == 5).all()
    assert np.array_equal(save_flatten(document), before)
    document.validate()


def test_add_is_unavailable_when_the_palette_has_no_transparent_index(panel):
    """There is no colour meaning "empty" in such a palette, so the command is
    greyed with the reason on it rather than picking one."""
    document = indexed_document_with_transparent_index(None)
    panel.set_document(document)
    assert panel.add_button.isEnabled() is False
    assert "no transparent index" in panel.add_button.toolTip()

    # And calling it anyway (via a shortcut, say) must be inert, not a
    # traceback out of a Qt slot.
    panel.add_layer()
    assert len(document.layers) == 1


def test_delete_removes_the_selected_layer_and_stops_at_the_last_one(panel):
    document = rgba_document(3)
    panel.set_document(document)
    panel.list.setCurrentRow(0)  # display top == model index 2
    doomed = document.layers[2]

    panel.delete_layer()
    assert len(document.layers) == 2
    assert doomed not in document.layers

    panel.delete_layer()
    assert len(document.layers) == 1
    assert panel.delete_button.isEnabled() is False

    # A document with no layers has no valid state to be in.
    panel.delete_layer()
    assert len(document.layers) == 1
    document.validate()


def test_the_stack_operations_notify_the_window(panel):
    """The canvas is repainted off this signal; a missed emit leaves the user
    looking at a layer they just deleted."""
    document = rgba_document(1)
    panel.set_document(document)
    fired = []
    panel.document_changed.connect(lambda: fired.append(True))

    panel.add_layer()
    panel.duplicate_layer()
    panel.delete_layer()
    assert len(fired) == 3


def _record_layer_count_at_commit_request(panel, document):
    """How many layers the document held each time the panel asked for a
    commit, which is what shows the request came before the edit."""
    seen = []
    panel.commit_requested.connect(lambda: seen.append(len(document.layers)))
    return seen


@pytest.mark.parametrize(
    "op, layers_after",
    [("duplicate_layer", 4), ("delete_layer", 2), ("merge_down", 2)],
)
def test_copying_removing_or_merging_a_layer_asks_for_a_commit_first(
    panel, op, layers_after
):
    """A tool holding uncommitted content has latched the layer these act on,
    and only the window can land it: this panel has no canvas."""
    document = rgba_document(3)
    panel.set_document(document)
    panel.list.setCurrentRow(0)  # display top == model index 2
    seen = _record_layer_count_at_commit_request(panel, document)

    getattr(panel, op)()

    assert len(document.layers) == layers_after
    assert seen == [3]


def test_adding_and_reordering_ask_for_no_commit(panel):
    """Each keeps the layer a live tool latched, so landing the tool would end
    a gesture for no reason."""
    document = rgba_document(3)
    panel.set_document(document)
    panel.list.setCurrentRow(1)
    seen = _record_layer_count_at_commit_request(panel, document)

    panel.add_layer()
    panel.raise_layer()
    panel.lower_layer()

    assert len(document.history.undo_items()) == 3
    assert seen == []


def test_a_guarded_no_op_asks_for_no_commit(panel):
    """Merging the bottom layer and deleting the only one are both inert."""
    document = rgba_document(2)
    panel.set_document(document)
    panel.list.setCurrentRow(1)  # display bottom == model index 0
    seen = _record_layer_count_at_commit_request(panel, document)

    panel.merge_down()
    assert len(document.layers) == 2

    alone = rgba_document(1)
    panel.set_document(alone)
    panel.delete_layer()
    panel.merge_down()
    assert len(alone.layers) == 1
    assert seen == []


def test_a_refused_merge_asks_for_no_commit(panel, monkeypatch):
    """Otherwise a merge that records nothing would still land the tool."""
    document = rgba_document(3)
    document.layers[2].set_blend_mode(BlendMode.MULTIPLY)
    panel.set_document(document)
    panel.list.setCurrentRow(0)  # display top == model index 2
    seen = _record_layer_count_at_commit_request(panel, document)
    shown = []
    monkeypatch.setattr(
        "PyQt5.QtWidgets.QMessageBox.information",
        lambda parent, title, text, *a, **k: shown.append(text),
    )

    panel.merge_down()

    assert len(shown) == 1 and "not associative" in shown[0]
    assert len(document.layers) == 3
    assert seen == []


def test_added_layers_are_named_distinguishably(panel):
    """Two rows both reading "Layer" cannot be told apart, which matters the
    moment setting a blend mode on one of them is the point."""
    document = rgba_document(1)
    panel.set_document(document)
    panel.add_layer()
    panel.add_layer()
    names = [layer.name for layer in document.layers]
    assert len(names) == len(set(names))


# ----------------------------------------------------------------------
# Sequences
# ----------------------------------------------------------------------


def test_reopening_a_document_leaves_no_stale_rows(panel):
    """Open A, open B, close, open A again. This is where a panel leaks the
    previous document's rows and selection."""
    first, second = indexed_document(3), rgba_document(2)
    panel.set_document(first)
    panel.set_document(second)
    assert row_labels(panel) == ["R1", "R0"]

    panel.set_document(None)
    assert row_labels(panel) == []

    panel.set_document(first)
    assert row_labels(panel) == ["L2", "L1", "L0"]
    assert panel.document is first


def test_hiding_and_showing_the_dock_keeps_its_contents(panel):
    panel.set_document(indexed_document(3))
    panel.show()
    panel.hide()
    assert panel.isVisible() is False
    panel.show()
    assert row_labels(panel) == ["L2", "L1", "L0"]


def test_floating_and_redocking_keeps_its_contents(panel, qapp):
    from PyQt5.QtWidgets import QMainWindow

    host = QMainWindow()
    host.addDockWidget(Qt.RightDockWidgetArea, panel)
    panel.set_document(indexed_document(3))
    try:
        panel.setFloating(True)
        assert panel.isFloating() is True
        panel.setFloating(False)
        assert host.dockWidgetArea(panel) == Qt.RightDockWidgetArea
        assert row_labels(panel) == ["L2", "L1", "L0"]
    finally:
        host.close()
        host.deleteLater()


# ----------------------------------------------------------------------
# The invariant
# ----------------------------------------------------------------------


def drive_every_control(panel, document):
    """Every control this panel exposes, in turn.

    **Bounded by what this build enables.** The exposed set is visibility,
    rename, reorder and selection, opacity and blend on a truecolour document,
    and add/duplicate/delete. `merge_down` is deliberately *not* exercised,
    because nothing reachable here calls it. Whatever enables that last
    disabled button must widen this function, or "drive every control" becomes
    a completeness claim that is no longer true.

    **The per-row loop re-reads `count()` every iteration** and the stack
    operations run outside it. Add and Duplicate grow the list while Delete
    shrinks it, so a `range(count())` fixed at entry would walk off the end and
    `item(row)` would hand back None.
    """
    row = 0
    while row < panel.list.count():
        panel.list.setCurrentRow(row)
        item = panel.list.item(row)
        item.setCheckState(Qt.Unchecked)
        item.setCheckState(Qt.Checked)
        item.setText(f"renamed {row}")
        panel.raise_layer()
        panel.lower_layer()
        if panel.opacity.isEnabled():
            for value in (0, 55, 100):
                panel.opacity.setValue(value)
        if panel.blend.isEnabled():
            for position in range(panel.blend.count()):
                panel.blend.setCurrentIndex(position)
        row += 1

    # The frame row: stepping, a delay edit, and the onion toggle.
    panel.set_frame_view(True)
    for delta in (+1, -1, +1):
        panel.step_frame(delta)
    for value in (10, 65530, 120):
        panel.frame_delay.setValue(value)
        panel.frame_delay.editingFinished.emit()
    panel.onion_button.toggle()
    panel.set_frame_view(False)

    # The stack-size operations, outside the loop above because they change
    # what that loop would be iterating over.
    before = len(document.layers)
    panel.add_layer()
    panel.duplicate_layer()
    panel.delete_layer()
    while len(document.layers) > before:
        panel.delete_layer()
    panel.delete_layer()  # and again at the floor, where it must be inert


@pytest.mark.parametrize(
    "make_document", [indexed_document, rgba_document], ids=["indexed", "truecolour"]
)
def test_no_reachable_control_can_break_the_document(panel, make_document):
    """The invariant the whole panel is written to: nothing here may leave the
    document unable to validate or unable to flatten.

    Both failure modes are quiet. An unsupported blend mode raises inside a Qt
    paint(), where the traceback goes to stderr. An indexed document with an
    opacity set composites fine and then refuses to save, much later and in an
    unrelated file, far from the control that caused it."""
    document = make_document()
    panel.set_document(document)
    drive_every_control(panel, document)

    document.validate()
    save_flatten(document)


#: The dock's narrowest with Frame View off, measured in a fresh process under
#: the applied theme: the row of six 24px stack icons plus the body margins.
NARROWEST_DOCK = 192


def stack_buttons(panel):
    return (
        (panel.add_button, "Add"),
        (panel.group_button, "Group"),
        (panel.duplicate_button, "Duplicate"),
        (panel.delete_button, "Delete"),
        (panel.raise_button, "Raise"),
        (panel.lower_button, "Lower"),
        (panel.merge_button, "Merge Down"),
    )


def test_the_panel_stays_narrow(qapp):
    """A guard on a number that took four attempts to get down, then was
    raised on purpose.

    It was 379px because four push buttons sat in one row, and buttons side by
    side floor the width of the dock containing them. Stacking them and moving
    every button to `QToolButton` reached 162. It rose to 192 deliberately when
    all six stack buttons went into one row to give the list more height. This
    fails if some future control quietly re-inflates it, which is exactly how
    it got to 379 in the first place, since nothing about a too-wide dock
    breaks.

    Themed, and the panel built afterwards, so it measures the program's real
    font rather than whatever an earlier test left on the application.
    """
    from daubed.ui.theme import apply_theme

    apply_theme(qapp)
    panel = LayersPanel()
    try:
        panel.set_document(indexed_document())
        assert panel.minimumSizeHint().width() <= NARROWEST_DOCK
    finally:
        panel.deleteLater()


def test_the_buttons_shrink_to_their_labels(panel):
    """`QPushButton` reserves ~80px for any one-word label; `QToolButton` asks
    for what it needs. That difference is the whole width fix, and an icon-only
    one shrinks further, to a 24px square."""
    from PyQt5.QtWidgets import QToolButton

    for button, _label in stack_buttons(panel):
        assert isinstance(button, QToolButton)
        assert button.minimumSizeHint().width() <= 24
    for button in panel.unbuilt_buttons:
        assert isinstance(button, QToolButton)
        assert button.minimumSizeHint().width() < 120


def test_the_stack_buttons_are_icon_only_and_keep_their_names(panel):
    """Each shows a glyph and no text. The label stays on the button (so
    `text()` and the accessible name are unchanged) and is repeated in the
    tooltip in front of the status tip, because the face is now the only place
    it was visible. Add rewrites its tips per document, so it is checked after
    one is shown, on both sides of its gate."""
    for document in (None, rgba_document(), indexed_document_with_transparent_index(None)):
        panel.set_document(document)
        for button, label in stack_buttons(panel):
            assert button.toolButtonStyle() == Qt.ToolButtonIconOnly
            assert not button.icon().isNull()
            assert button.text() == label
            assert button.toolTip().startswith(f"{label}. ")
            assert button.statusTip()
            assert button.statusTip() in button.toolTip()


def test_reload_icons_repaints_the_stack_buttons(panel, qapp):
    """Compared on pixels: the QIcon object is replaced either way, so
    identity would pass on a re-issue that drew the same artwork."""
    from daubed.ui.theme import apply_palette

    # Group uses the Qt style's folder artwork rather than theme-tinted ink.
    themed = [(button, label) for button, label in stack_buttons(panel) if label != "Group"]

    def pixels():
        images = [
            button.icon().pixmap(16, 16).toImage() for button, _ in themed
        ]
        return [bytes(image.bits().asstring(image.byteCount())) for image in images]

    apply_palette(qapp, "light")
    panel.reload_icons()
    light = pixels()

    apply_palette(qapp, "dark")
    panel.reload_icons()
    for label, before, after in zip(
        (label for _, label in themed), light, pixels()
    ):
        assert after != before, label


def test_the_onion_button_keeps_the_frame_onion_artwork(panel):
    """The View menu's Onion Skin row reuses this art, so the button must still
    wear it, as built and after a theme's re-issue."""
    from PyQt5.QtGui import QPalette

    from daubed.ui import icons

    def pixels(icon):
        image = icon.pixmap(16, 16).toImage()
        return bytes(image.bits().asstring(image.byteCount()))

    palette = panel.onion_button.palette()
    expected = icons.provider().surface_icon(
        "frame-onion", palette.color(QPalette.Active, QPalette.Button),
        ink=palette.color(QPalette.Active, QPalette.ButtonText))
    assert pixels(panel.onion_button.icon()) == pixels(expected)
    panel.reload_icons()
    assert pixels(panel.onion_button.icon()) == pixels(expected)


def _shown_at_the_default_width(qapp, document) -> LayersPanel:
    """Themed, at the width the window requests for the dock, and tall enough
    that nothing is squeezed."""
    from PyQt5.QtGui import QFontMetrics

    from daubed.ui.layers_panel import DEFAULT_WIDTH_IN_FONT_HEIGHTS
    from daubed.ui.theme import apply_theme

    apply_theme(qapp)
    panel = LayersPanel()
    panel.set_document(document)
    width = round(DEFAULT_WIDTH_IN_FONT_HEIGHTS * QFontMetrics(panel.font()).height())
    panel.resize(width, 600)
    panel.show()
    qapp.processEvents()
    return panel


@pytest.mark.parametrize(
    "make_document, budget",
    [(rgba_document, 75), (indexed_document, 100)],
    ids=["truecolour", "indexed"],
)
def test_the_controls_leave_the_list_most_of_the_dock(qapp, make_document, budget):
    """The height under the list, at the dock's default width. Measured 70px
    truecolour and 94px indexed; the four button rows, the two-row form and a
    wrapped note it replaced took 209px and 277px in the default window."""
    panel = _shown_at_the_default_width(qapp, make_document())
    try:
        contents = panel.widget()
        under = contents.height() - (panel.list.geometry().bottom() + 1)
        assert under <= budget
    finally:
        panel.hide()
        panel.deleteLater()


def test_the_stack_icons_share_one_row_with_opacity_and_blend_beneath(qapp):
    """Under the list: one row holding all stack buttons in order, then
    Opacity's label, slider and combo on the next, with no gap between rows
    beyond the layout's own spacing and nothing under the last one.

    Revert: give Merge Down a row of its own. It drops below the other five.
    """
    from PyQt5.QtCore import QPoint, QRect
    from PyQt5.QtWidgets import QLabel

    panel = _shown_at_the_default_width(qapp, rgba_document())
    try:
        contents = panel.widget()

        def box(widget) -> QRect:
            return QRect(widget.mapTo(contents, QPoint(0, 0)), widget.size())

        opacity_label = next(
            label
            for label in contents.findChildren(QLabel)
            if label.text() == "Opacity"
        )
        buttons = [box(button) for button, _ in stack_buttons(panel)]
        blending = [box(opacity_label), box(panel.opacity), box(panel.blend)]
        spacing = contents.layout().spacing()

        for row in (buttons, blending):
            assert len({rect.center().y() for rect in row}) == 1
            assert all(a.right() < b.left() for a, b in zip(row, row[1:]))
        buttons_top = min(rect.top() for rect in buttons)
        buttons_bottom = max(rect.bottom() for rect in buttons)
        blending_top = min(rect.top() for rect in blending)
        blending_bottom = max(rect.bottom() for rect in blending)

        assert 0 < buttons_top - box(panel.list).bottom() <= spacing + 1
        assert 0 < blending_top - buttons_bottom <= spacing + 1
        assert panel.note.isHidden()
        margin = contents.layout().contentsMargins().bottom()
        assert contents.height() - 1 - blending_bottom <= margin
    finally:
        panel.hide()
        panel.deleteLater()


def test_the_note_is_hidden_on_truecolour_and_one_line_on_indexed(qapp):
    """An empty note must not keep its line, and the indexed reason is too
    long for one line at the dock's width, so the face is short and the full
    sentence is the tooltip. With nothing open the note says so."""
    from daubed.ui.layers_panel import INDEXED_BLEND_REASON

    panel = _shown_at_the_default_width(qapp, rgba_document())
    try:
        note = panel.note
        assert note.isHidden()

        panel.set_document(indexed_document())
        qapp.processEvents()
        assert not note.isHidden()
        assert note.toolTip() == INDEXED_BLEND_REASON
        assert note.height() < 2 * note.fontMetrics().lineSpacing()

        panel.set_document(None)
        qapp.processEvents()
        assert not note.isHidden()
        assert note.text() == "No image open."
    finally:
        panel.hide()
        panel.deleteLater()


# ----------------------------------------------------------------------
# Thumbnails
# ----------------------------------------------------------------------
#
# The fixture's palette has index 0 transparent, 1 red and 2 opaque black, and
# layer n is filled with n % 3, so L0 is fully transparent and L1 solid red.
# Pixels are compared as raw uint32, never as `QColor`s.

RED = 0xFFFF0000
BLACK = 0xFF000000


def icon_centre(item, box=DEFAULT_THUMBNAIL_BOX, mode=None) -> int:
    from PyQt5.QtGui import QIcon

    icon = item.icon()
    assert not icon.isNull()
    pixmap = icon.pixmap(box, box, QIcon.Normal if mode is None else mode)
    image = pixmap.toImage()
    return image.pixel(image.width() // 2, image.height() // 2)


def list_base(panel) -> int:
    from PyQt5.QtGui import QPalette

    return panel.list.palette().color(QPalette.Base).rgb()


@pytest.fixture
def renders(monkeypatch):
    """Every thumbnail render the panel's cache performs, by layer uid."""
    calls = []
    real = layer_thumbnail.render_layer_thumbnail

    def counting(layer, palette, box):
        calls.append(layer.uid)
        return real(layer, palette, box)

    monkeypatch.setattr(layer_thumbnail, "render_layer_thumbnail", counting)
    return calls


def test_rows_carry_their_layers_thumbnail_at_the_default_size(panel):
    """A transparent layer reads as the list's own background, not black."""
    panel.set_document(indexed_document(3))

    assert panel.list.iconSize() == QSize(DEFAULT_THUMBNAIL_BOX, DEFAULT_THUMBNAIL_BOX)
    assert icon_centre(panel.list.item(1)) == RED  # L1
    assert icon_centre(panel.list.item(0)) == BLACK  # L2
    assert icon_centre(panel.list.item(2)) == list_base(panel)  # L0


def test_a_hidden_layer_keeps_its_thumbnail(panel):
    """A thumbnail shows what the layer holds, not what the stack shows."""
    document = indexed_document(3)
    commands.set_layer_field(document, 1, "visible", False)
    panel.set_document(document)

    assert panel.list.item(1).checkState() == Qt.Unchecked
    assert icon_centre(panel.list.item(1)) == RED


def test_the_current_row_is_not_tinted_with_the_highlight(panel):
    from PyQt5.QtGui import QIcon

    panel.set_document(indexed_document(3))
    item = panel.list.item(1)
    assert icon_centre(item, mode=QIcon.Selected) == icon_centre(item) == RED


def test_sync_updates_the_icon_in_place_without_a_rebuild(panel):
    """A stroke changes pixels but not the list, so the rows survive: a rebuild
    would drop an open rename editor and the current row with it."""
    document = indexed_document(3)
    panel.set_document(document)
    item = panel.list.item(1)
    assert icon_centre(item) == RED

    document.layers[1].pixels[...] = 2
    document.layers[1].touch()
    panel.sync_thumbnails()

    assert panel.list.item(1) is item
    assert icon_centre(item) == BLACK


def test_an_icon_write_records_nothing_and_reverts_nothing(panel):
    """`setIcon` emits `itemChanged`, which `_on_item_changed` reads back into
    the model. The window syncs after a menu edit and before the rebuild that
    follows it, so the row is stale exactly then: an unguarded write would
    record an edit putting the old visibility and name back."""
    document = indexed_document(3)
    panel.set_document(document)
    commands.set_layer_field(document, 1, "visible", False)
    commands.set_layer_field(document, 2, "name", "Renamed")
    before = document.history.undo_items()
    notified = []
    panel.document_changed.connect(lambda: notified.append(True))

    panel.sync_thumbnails()

    assert document.history.undo_items() == before
    assert document.layers[1].visible is False
    assert document.layers[2].name == "Renamed"
    assert notified == []


def test_a_rebuild_renders_only_what_changed(panel, renders):
    """The window rebuilds this panel on every undo, so a rebuild with nothing
    changed has to be all cache hits."""
    document = indexed_document(3)
    panel.set_document(document)
    assert len(renders) == 3

    panel.set_document(document)
    panel.sync_thumbnails()
    assert len(renders) == 3

    document.layers[0].touch()
    panel.set_document(document)
    assert renders[3:] == [document.layers[0].uid]


def test_a_size_change_rerenders_every_layer_once(panel, renders):
    document = indexed_document(3)
    panel.set_document(document)
    renders.clear()

    assert MIN_THUMBNAIL_BOX != DEFAULT_THUMBNAIL_BOX
    panel.set_thumbnail_box(MIN_THUMBNAIL_BOX)

    assert sorted(renders) == sorted(layer.uid for layer in document.layers)
    assert panel.list.iconSize() == QSize(MIN_THUMBNAIL_BOX, MIN_THUMBNAIL_BOX)
    assert icon_centre(panel.list.item(1), MIN_THUMBNAIL_BOX) == RED
    image = panel.list.item(1).icon().pixmap(MIN_THUMBNAIL_BOX).toImage()
    assert max(image.width(), image.height()) == MIN_THUMBNAIL_BOX


def test_off_shows_no_icons_and_the_rows_are_as_tall_as_before_thumbnails(qapp):
    """Off is the panel as it was before thumbnails existed: a panel built at
    Off is the reference, and switching a live one to Off must land on it."""
    plain = LayersPanel(box=THUMBNAILS_OFF)
    live = LayersPanel()
    try:
        plain.set_document(indexed_document(3))
        live.set_document(indexed_document(3))
        plain_height = plain.list.sizeHintForRow(0)
        assert live.list.sizeHintForRow(0) > plain_height

        live.set_thumbnail_box(THUMBNAILS_OFF)

        for panel in (plain, live):
            assert all(
                panel.list.item(row).icon().isNull()
                for row in range(panel.list.count())
            )
        assert live.list.sizeHintForRow(0) == plain_height
        # Against a bare list, not `plain`: both panels would share any mistake.
        bare = QListWidget()
        assert live.list.iconSize() == plain.list.iconSize() == bare.iconSize()
        bare.deleteLater()
        assert len(live._thumbnails) == 0
    finally:
        plain.deleteLater()
        live.deleteLater()


def test_the_box_is_normalised(panel):
    panel.set_thumbnail_box(8)
    assert panel.thumbnail_box == MIN_THUMBNAIL_BOX
    panel.set_thumbnail_box(500)
    assert panel.thumbnail_box == MAX_THUMBNAIL_BOX
    panel.set_thumbnail_box(-1)
    assert panel.thumbnail_box == THUMBNAILS_OFF


def test_closing_or_switching_documents_prunes_the_cache(panel):
    first = indexed_document(3)
    second = rgba_document(2)
    panel.set_document(first)
    panel.set_document(second)
    assert not any(layer.uid in panel._thumbnails for layer in first.layers)
    assert len(panel._thumbnails) == 2

    panel.set_document(None)
    assert len(panel._thumbnails) == 0


def assert_rows_show_their_own_layers(panel) -> None:
    """Each row's icon is the colour its own layer is filled with."""
    colour = {0: list_base(panel), 1: RED, 2: BLACK}
    layers = panel.document.layers
    for row in range(panel.list.count()):
        layer = layers[panel._model_index_for(row)]
        assert panel.list.item(row).text() == layer.name
        assert icon_centre(panel.list.item(row)) == colour[int(layer.pixels[0, 0])], (
            layer.name
        )


def test_thumbnails_stay_with_their_layers_through_a_reorder_and_a_deleted_undo(panel):
    """Reordering bumps no layer's revision, so every layer here keeps the same
    cache key throughout: only the uid tells their thumbnails apart."""
    document = indexed_document(3)
    panel.set_document(document)
    assert_rows_show_their_own_layers(panel)

    assert commands.move_layer(document, 0, 2)
    panel.set_document(document)
    assert [layer.name for layer in document.layers] == ["L1", "L2", "L0"]
    assert_rows_show_their_own_layers(panel)

    commands.remove_layer(document, 1)
    panel.set_document(document)
    assert_rows_show_their_own_layers(panel)

    document.history.undo(document)
    panel.set_document(document)
    assert len(document.layers) == 3
    assert_rows_show_their_own_layers(panel)


def test_switching_documents_shows_each_documents_own_thumbnails(panel):
    """Same palette, same size, same untouched revisions: two documents whose
    layers differ only in their pixels and their uids."""
    first = indexed_document(3)
    second = indexed_document(3)
    for n, layer in enumerate(second.layers):
        layer.pixels[...] = (n + 1) % 3

    for document in (first, second, first):
        panel.set_document(document)
        assert_rows_show_their_own_layers(panel)


def test_a_theme_switch_repaints_the_thumbnail_backdrop(panel):
    """The backdrop is the list's base colour, filled outside the cache, so
    nothing re-renders on a theme switch and the icons must be re-issued."""
    from PyQt5.QtGui import QColor, QPalette

    panel.set_document(indexed_document(3))
    palette = panel.list.palette()
    palette.setColor(QPalette.Base, QColor(12, 34, 56))
    panel.list.setPalette(palette)

    panel.reload_icons()

    assert icon_centre(panel.list.item(2)) == 0xFF0C2238


@pytest.mark.parametrize("box", [THUMBNAILS_OFF, MAX_THUMBNAIL_BOX])
def test_a_long_name_elides_rather_than_scrolling_the_list(panel, qapp, box):
    """The name gives way, not the dock, and not by scrolling sideways either:
    a list sizes each row to its own hint, so without the delegate a long name
    widened the rows past the viewport and was clipped mid-glyph."""
    document = indexed_document(3)
    commands.set_layer_field(document, 0, "name", "A rather long layer name " * 4)
    panel.set_thumbnail_box(box)
    panel.set_document(document)
    panel.resize(NARROWEST_DOCK, 400)
    panel.show()
    qapp.processEvents()
    try:
        assert panel.minimumSizeHint().width() <= NARROWEST_DOCK
        assert panel.list.horizontalScrollBar().maximum() == 0
        viewport = panel.list.viewport().width()
        for row in range(panel.list.count()):
            rect = panel.list.visualItemRect(panel.list.item(row))
            assert rect.width() <= viewport
    finally:
        panel.hide()


# ----------------------------------------------------------------------
# Thumbnails at the device pixel ratio
# ----------------------------------------------------------------------
# Offscreen is always ratio 1, so these pin the list's ratio by hand. The
# device sides are what Qt asks an icon for at each ratio (`QSize * qreal`).

DEVICE_SIDES = [
    (1.0, 32, 32),
    (1.0, MAX_THUMBNAIL_BOX, 64),
    (2.0, 32, 64),
    (2.0, MAX_THUMBNAIL_BOX, 128),
    (1.25, 32, 40),
    (1.25, MAX_THUMBNAIL_BOX, 80),
    (1.5, 32, 48),
    (1.5, MAX_THUMBNAIL_BOX, 96),
]


def at_ratio(panel, monkeypatch, ratio: float) -> None:
    monkeypatch.setattr(panel.list, "devicePixelRatioF", lambda: ratio)


@pytest.fixture
def pixmaps(monkeypatch):
    """Every pixmap the panel builds an icon from. `QIcon.pixmap` hands back a
    copy re-tagged at the screen's ratio, so the icon cannot be asked."""
    from daubed.ui import layers_panel

    built = []
    real = layers_panel._thumbnail_pixmap

    def recording(image, base):
        pixmap = real(image, base)
        built.append(pixmap)
        return pixmap

    monkeypatch.setattr(layers_panel, "_thumbnail_pixmap", recording)
    return built


def checker_document(side: int) -> Document:
    """One opaque layer, red and black alternating every pixel: any resampling
    on the way to the screen blends neighbours and breaks the pattern."""
    pixels = np.zeros((side, side, 4), dtype=np.uint8)
    pixels[..., 3] = 255
    ys, xs = np.indices((side, side))
    pixels[(ys + xs) % 2 == 0, 0] = 255
    return Document(
        size=Size(side, side),
        kind=PixelKind.RGBA8,
        layers=[Layer(pixels=pixels, name="Checker")],
    )


def icon_width(item) -> int:
    (size,) = item.icon().availableSizes()
    return size.width()


@pytest.mark.parametrize("ratio, box, device", DEVICE_SIDES)
def test_thumbnails_are_built_at_the_lists_device_pixel_ratio(
    panel, monkeypatch, pixmaps, ratio, box, device
):
    """At 2x a 1x pixmap is scaled up into twice its pixels and reads soft."""
    at_ratio(panel, monkeypatch, ratio)
    panel.set_thumbnail_box(box)
    panel.set_document(indexed_document(3))

    assert panel.list.iconSize() == QSize(box, box)
    # The fixture is 4x3, so the long side fills the box.
    want = QSize(device, device * 3 // 4)
    assert panel.list.item(1).icon().availableSizes() == [want]
    assert len(pixmaps) == 3
    for pixmap in pixmaps:
        assert pixmap.size() == want
        assert pixmap.devicePixelRatio() == ratio
    assert icon_centre(panel.list.item(1), box) == RED


@pytest.mark.parametrize("ratio, box, device", DEVICE_SIDES)
def test_a_thumbnail_paints_one_image_pixel_per_device_pixel(
    panel, monkeypatch, ratio, box, device
):
    """Painted the way the list paints it, onto a surface at the ratio: a
    layer exactly one device box across comes out unresampled."""
    from PyQt5.QtCore import QRect
    from PyQt5.QtGui import QImage, QPainter

    at_ratio(panel, monkeypatch, ratio)
    panel.set_thumbnail_box(box)
    document = checker_document(device)
    panel.set_document(document)

    surface = QImage(device, device, QImage.Format_ARGB32_Premultiplied)
    surface.setDevicePixelRatio(ratio)
    surface.fill(0)
    painter = QPainter(surface)
    panel.list.item(0).icon().paint(painter, QRect(0, 0, box, box))
    painter.end()

    width, height = surface.width(), surface.height()
    bits = surface.constBits()
    bits.setsize(surface.sizeInBytes())
    painted = np.frombuffer(bits, dtype=np.uint32).reshape(height, -1)[:, :width]
    ys, xs = np.indices((device, device))
    expected = np.where((ys + xs) % 2 == 0, RED, BLACK).astype(np.uint32)
    assert np.array_equal(painted, expected)


@pytest.mark.parametrize("width, height", [(64, 51), (51, 64)])
def test_an_odd_short_side_at_2x_still_paints_unresampled(
    panel, monkeypatch, width, height
):
    """A short side odd in device pixels is half a logical pixel: the icon
    must still land one image pixel per device pixel, not be stretched."""
    from PyQt5.QtCore import QRect
    from PyQt5.QtGui import QImage, QPainter

    at_ratio(panel, monkeypatch, 2.0)
    panel.set_thumbnail_box(32)
    pixels = np.zeros((height, width, 4), dtype=np.uint8)
    pixels[..., 3] = 255
    ys, xs = np.indices((height, width))
    pixels[(ys + xs) % 2 == 0, 0] = 255
    panel.set_document(
        Document(
            size=Size(width, height),
            kind=PixelKind.RGBA8,
            layers=[Layer(pixels=pixels, name="Checker")],
        )
    )

    surface = QImage(64, 64, QImage.Format_ARGB32_Premultiplied)
    surface.setDevicePixelRatio(2.0)
    surface.fill(0)
    painter = QPainter(surface)
    panel.list.item(0).icon().paint(painter, QRect(0, 0, 32, 32))
    painter.end()

    bits = surface.constBits()
    bits.setsize(surface.sizeInBytes())
    painted = np.frombuffer(bits, dtype=np.uint32).reshape(64, -1)[:, :64]
    rows, cols = np.nonzero(painted)
    inked = painted[rows.min() : rows.max() + 1, cols.min() : cols.max() + 1]
    assert inked.shape == (height, width)
    ys, xs = np.indices(inked.shape)
    first = inked[0, 0]
    other = BLACK if first == RED else RED
    assert np.array_equal(inked, np.where((ys + xs) % 2 == 0, first, other))


def test_a_ratio_change_rebuilds_rather_than_reusing_the_cached_entry(
    panel, monkeypatch, renders
):
    document = indexed_document(3)
    uids = sorted(layer.uid for layer in document.layers)
    panel.set_document(document)
    assert icon_width(panel.list.item(1)) == DEFAULT_THUMBNAIL_BOX
    renders.clear()

    at_ratio(panel, monkeypatch, 2.0)
    panel.sync_thumbnails()
    assert sorted(renders) == uids
    assert icon_width(panel.list.item(1)) == 2 * DEFAULT_THUMBNAIL_BOX
    renders.clear()

    # Back again: the 2x entries must not be served at 1x either.
    at_ratio(panel, monkeypatch, 1.0)
    panel.sync_thumbnails()
    assert sorted(renders) == uids
    assert icon_width(panel.list.item(1)) == DEFAULT_THUMBNAIL_BOX
    renders.clear()

    panel.sync_thumbnails()
    assert renders == []


def test_a_screen_change_resyncs_the_thumbnails(panel, monkeypatch, renders):
    """Qt tells a window's widgets it moved screens with an event PyQt5 does
    not name; nothing else re-syncs the panel until the next edit."""
    from PyQt5.QtCore import QEvent
    from PyQt5.QtWidgets import QApplication

    panel.set_document(indexed_document(3))
    renders.clear()
    screen_change = QEvent(QEvent.Type(216))

    QApplication.sendEvent(panel, screen_change)
    assert renders == []

    at_ratio(panel, monkeypatch, 2.0)
    QApplication.sendEvent(panel, screen_change)
    assert len(renders) == 3
    assert icon_width(panel.list.item(1)) == 2 * DEFAULT_THUMBNAIL_BOX


def test_docking_or_floating_resyncs_the_thumbnails(panel, monkeypatch, renders):
    """Re-docking a floating panel onto a window on another screen sends no
    screen-change event to the panel, so `topLevelChanged` re-syncs too."""
    panel.set_document(indexed_document(3))
    renders.clear()

    panel.topLevelChanged.emit(True)
    assert renders == []

    at_ratio(panel, monkeypatch, 2.0)
    panel.topLevelChanged.emit(False)
    assert len(renders) == 3
    assert icon_width(panel.list.item(1)) == 2 * DEFAULT_THUMBNAIL_BOX


# ----------------------------------------------------------------------
# Thumbnails deferred past one event-loop turn
# ----------------------------------------------------------------------
# conftest pins the budget to infinity; these put it at 0, so each pass
# renders exactly one miss and leaves the rest to the timer.


def deferring(monkeypatch) -> None:
    from daubed.ui import layers_panel

    monkeypatch.setattr(layers_panel, "THUMBNAIL_TICK_BUDGET_MS", 0)


def is_placeholder(item) -> bool:
    from daubed.ui.layers_panel import _IMAGE_KEY_ROLE, _PLACEHOLDER

    key = item.data(_IMAGE_KEY_ROLE)
    return isinstance(key, tuple) and key[0] == _PLACEHOLDER


def placeholder_rows(panel) -> list[int]:
    return [row for row in range(panel.list.count()) if is_placeholder(panel.list.item(row))]


def colour_document(layers: int = 4, size: Size = Size(8, 4), shift: int = 0) -> Document:
    """Truecolour, each layer one opaque colour of its own, wider than tall."""
    return Document(
        size=size,
        kind=PixelKind.RGBA8,
        layers=[
            Layer(
                pixels=np.full(
                    (size.h, size.w, 4), (40 * n + shift, 200 - 40 * n, 90, 255), np.uint8
                ),
                name=f"C{n}",
            )
            for n in range(layers)
        ],
    )


def layer_colour(layer) -> int:
    r, g, b, _ = (int(v) for v in layer.pixels[0, 0])
    return 0xFF000000 | (r << 16) | (g << 8) | b


def icon_image(item):
    return item.icon().pixmap(DEFAULT_THUMBNAIL_BOX, DEFAULT_THUMBNAIL_BOX).toImage()


def drain(panel, qapp, seconds: float = 10.0) -> None:
    """Pump the event loop until nothing is pending, never calling the panel."""
    import time

    deadline = time.monotonic() + seconds
    while panel.has_pending_thumbnails:
        assert time.monotonic() < deadline, "thumbnails still pending"
        qapp.processEvents()


def test_a_switch_renders_one_row_and_holds_the_rest_at_their_real_size(
    panel, monkeypatch, renders
):
    """The placeholders are the size the thumbnails will be (the box across
    and half that down for an 8x4 canvas), and draining lands exactly what a
    synchronous render shows."""
    from daubed.ui import layers_panel

    deferring(monkeypatch)
    document = colour_document()

    panel.set_document(document)

    assert len(renders) == 1
    assert len(placeholder_rows(panel)) == 3
    assert panel.has_pending_thumbnails
    for row in range(panel.list.count()):
        assert panel.list.item(row).icon().availableSizes() == [
            QSize(DEFAULT_THUMBNAIL_BOX, DEFAULT_THUMBNAIL_BOX // 2)
        ]

    panel.render_pending()

    assert not panel.has_pending_thumbnails
    assert placeholder_rows(panel) == []
    assert sorted(renders) == sorted(layer.uid for layer in document.layers)
    monkeypatch.setattr(layers_panel, "THUMBNAIL_TICK_BUDGET_MS", math.inf)
    reference = LayersPanel()
    try:
        reference.set_document(document)
        for row in range(panel.list.count()):
            assert icon_image(panel.list.item(row)) == icon_image(reference.list.item(row))
    finally:
        reference.deleteLater()


def test_the_timer_drains_the_pending_rows_by_itself(panel, qapp, monkeypatch, renders):
    deferring(monkeypatch)
    document = colour_document()
    panel.set_document(document)
    assert len(renders) == 1

    drain(panel, qapp)

    assert sorted(renders) == sorted(layer.uid for layer in document.layers)
    assert placeholder_rows(panel) == []
    for row in range(panel.list.count()):
        layer = document.layers[panel._model_index_for(row)]
        assert icon_centre(panel.list.item(row)) == layer_colour(layer)


def test_a_one_layer_change_stays_synchronous(panel, monkeypatch, renders):
    """A stroke or a pixel undo misses one layer, and the first miss always
    renders at once, whatever the budget."""
    document = colour_document()
    panel.set_document(document)
    deferring(monkeypatch)
    renders.clear()

    document.layers[2].pixels[...] = (1, 2, 3, 255)
    document.layers[2].touch()
    panel.sync_thumbnails()

    assert renders == [document.layers[2].uid]
    assert not panel.has_pending_thumbnails
    assert placeholder_rows(panel) == []
    assert icon_centre(panel.list.item(panel._row_for(2))) == 0xFF010203


# Control: reverted by having the tick render the document current when the
# timer was first started instead of re-reading the panel; renders included
# the first document's layers and the assertions below went red.
def test_a_switch_while_a_batch_is_pending_renders_only_the_new_document(
    panel, qapp, monkeypatch, renders
):
    deferring(monkeypatch)
    first, second = colour_document(), colour_document(shift=20)
    panel.set_document(first)
    assert panel.has_pending_thumbnails
    renders.clear()

    panel.set_document(second)
    drain(panel, qapp)

    uids = sorted(layer.uid for layer in second.layers)
    assert sorted(renders) == uids
    assert len(panel._thumbnails) == len(uids)
    assert all(uid in panel._thumbnails for uid in uids)
    assert placeholder_rows(panel) == []
    for row in range(panel.list.count()):
        layer = second.layers[panel._model_index_for(row)]
        assert icon_centre(panel.list.item(row)) == layer_colour(layer)


def test_an_over_budget_palette_edit_keeps_each_rows_old_picture(
    panel, monkeypatch, renders
):
    """A palette edit misses every indexed layer in place. The rows not yet
    rendered keep the image they had rather than flashing a placeholder."""
    from daubed.ui.layers_panel import _IMAGE_KEY_ROLE

    document = indexed_document(3)
    panel.set_document(document)
    keys = [panel.list.item(row).data(_IMAGE_KEY_ROLE) for row in range(3)]
    deferring(monkeypatch)
    renders.clear()

    assert commands.set_palette(document, document.palette.with_entry(1, (0, 0, 255, 255)))
    panel.sync_thumbnails()

    assert len(renders) == 1
    assert panel.has_pending_thumbnails
    assert placeholder_rows(panel) == []
    after = [panel.list.item(row).data(_IMAGE_KEY_ROLE) for row in range(3)]
    assert sum(old == new for old, new in zip(keys, after)) == 2

    panel.render_pending()
    assert icon_centre(panel.list.item(1)) == 0xFF0000FF  # L1


# Control: reverted by mapping every pending uid to None instead of its
# previous image; the rebuild the undo runs then showed placeholders, red.
def test_undoing_a_palette_edit_through_the_window_shows_no_placeholder(
    window, monkeypatch
):
    """Every undo rebuilds the rows, and undoing a palette edit misses every
    indexed layer: without the old pictures each undo press would flash."""
    document = indexed_document(5)
    window._adopt_document(document, None)
    panel = window.layers_panel
    assert commands.set_palette(document, document.palette.with_entry(1, (0, 0, 255, 255)))
    window._after_history_change()
    assert not panel.has_pending_thumbnails
    assert icon_centre(panel.list.item(panel._row_for(1))) == 0xFF0000FF
    deferring(monkeypatch)

    window.undo()

    assert document.palette.entries[1].tolist() == [255, 0, 0, 255]
    assert panel.has_pending_thumbnails
    assert placeholder_rows(panel) == []


# Control: reverted by letting a pass render while a batch is already pending;
# the undo's title sync rendered a second layer in the same turn, red.
def test_an_undo_spends_one_budget_although_the_window_syncs_twice(
    window, monkeypatch, renders
):
    """An undo rebuilds the rows and then syncs them from the title refresh,
    both in one turn; only the first pass may render."""
    document = indexed_document(5)
    window._adopt_document(document, None)
    panel = window.layers_panel
    assert commands.set_palette(document, document.palette.with_entry(1, (0, 0, 255, 255)))
    window._after_history_change()
    assert not panel.has_pending_thumbnails
    deferring(monkeypatch)
    passes = []
    real = panel._apply_thumbnails
    monkeypatch.setattr(
        panel, "_apply_thumbnails", lambda *a, **k: (passes.append(1), real(*a, **k))[1]
    )
    renders.clear()

    window.undo()

    assert len(passes) >= 2
    assert len(renders) == 1
    assert panel.has_pending_thumbnails
    panel.render_pending()
    assert len(renders) == len(document.layers)


def test_a_tick_inside_a_held_guard_leaves_it_held(panel, monkeypatch, renders):
    """The tick can fire inside a nested `processEvents` (a progress pump)
    while the guard is held; clearing it there would let a stale row record
    an edit once the tick returned."""
    deferring(monkeypatch)
    panel.set_document(colour_document())
    renders.clear()
    panel._rebuilding = True
    try:
        panel._render_deferred_thumbnails()
        assert len(renders) == 1
        assert panel._rebuilding is True
    finally:
        panel._rebuilding = False


# Control: reverted to a box-square placeholder; the row shrank on the swap.
def test_a_placeholder_row_is_as_tall_as_the_thumbnail_that_replaces_it(
    panel, monkeypatch
):
    """The row is as tall as its icon, and an 8x2 canvas thumbnails at 32x8:
    a 32x32 stand-in would make the row jump when the thumbnail landed."""
    deferring(monkeypatch)
    panel.set_document(colour_document(size=Size(8, 2)))
    (row, *_) = placeholder_rows(panel)
    before = panel.list.sizeHintForRow(row)

    panel.render_pending()

    assert not is_placeholder(panel.list.item(row))
    assert panel.list.sizeHintForRow(row) == before


# Control: reverted by calling `_apply_thumbnails` from the tick without the
# `_rebuilding` guard; the renamed row's icon write recorded a rename back.
def test_a_deferred_icon_write_records_nothing_and_reverts_nothing(
    panel, qapp, monkeypatch
):
    """`test_an_icon_write_records_nothing_and_reverts_nothing` for the
    timer's path: the rows are stale between the edits and the rebuild.
    Both edits are on layers whose rows are still pending (the hidden list
    renders top-down, so layer 2's row is the one rendered at once)."""
    deferring(monkeypatch)
    document = indexed_document(3)
    panel.set_document(document)
    commands.set_layer_field(document, 1, "visible", False)
    commands.set_layer_field(document, 0, "name", "Renamed")
    before = document.history.undo_items()
    notified = []
    panel.document_changed.connect(lambda: notified.append(True))

    drain(panel, qapp)

    assert document.history.undo_items() == before
    assert document.layers[1].visible is False
    assert document.layers[0].name == "Renamed"
    assert notified == []


@pytest.mark.parametrize("leave", ["close", "off"])
def test_closing_or_turning_off_stops_the_timer_and_leaves_no_placeholder(
    panel, monkeypatch, leave
):
    deferring(monkeypatch)
    panel.set_document(colour_document())
    assert panel.has_pending_thumbnails

    if leave == "close":
        panel.set_document(None)
        assert panel.list.count() == 0
    else:
        panel.set_thumbnail_box(THUMBNAILS_OFF)
        assert all(
            panel.list.item(row).icon().isNull() for row in range(panel.list.count())
        )

    assert not panel.has_pending_thumbnails
    assert placeholder_rows(panel) == []


def test_a_tick_renders_a_row_on_screen_before_one_off_it(qapp, monkeypatch, renders):
    """The active layer here is the bottom one, so the switch scrolls the list
    to its end; the next tick renders there, not the next row from the top."""
    deferring(monkeypatch)
    panel = LayersPanel()
    try:
        panel.resize(250, 300)
        panel.show()
        qapp.processEvents()
        document = indexed_document(20)
        document.active_index = 0
        panel.set_document(document)
        listing = panel.list

        def on_screen(row: int) -> bool:
            rect = listing.visualItemRect(listing.item(row))
            return listing.viewport().rect().intersects(rect)

        assert on_screen(19) and not on_screen(1)
        renders.clear()

        panel._render_deferred_thumbnails()

        (uid,) = renders
        row = next(r for r in range(listing.count()) if listing.item(r).data(Qt.UserRole) == uid)
        assert on_screen(row)
    finally:
        panel.hide()
        panel.deleteLater()


# ----------------------------------------------------------------------
# The frame row
# ----------------------------------------------------------------------
#
# `animation()` has five layers, L2 hidden, so the frames are L0, L1, L3, L4.


def animation(delays=(100, 60, 200, 80, 40)) -> Document:
    document = indexed_document(len(delays))
    for layer, delay in zip(document.layers, delays):
        layer.frame = None if delay is None else FrameInfo(delay)
    document.layers[2].visible = False
    return document


def select(panel, index: int) -> None:
    panel.list.setCurrentRow(panel._row_for(index))
    assert panel.document.active_index == index


@pytest.fixture
def framed(panel):
    panel.set_document(animation())
    panel.set_frame_view(True)
    select(panel, 0)
    return panel


def test_the_frame_row_shows_only_in_frame_view(panel):
    panel.set_document(animation())
    assert panel.frame_row.isHidden()
    panel.set_frame_view(True)
    assert not panel.frame_row.isHidden()
    panel.set_frame_view(False)
    assert panel.frame_row.isHidden()


def test_next_walks_the_visible_frames_and_wraps(framed):
    visited = []
    for _ in range(4):
        assert framed.step_frame(+1)
        visited.append(framed.document.active_index)
    assert visited == [1, 3, 4, 0]


def test_previous_walks_the_visible_frames_backwards_and_wraps(framed):
    visited = []
    for _ in range(4):
        assert framed.step_frame(-1)
        visited.append(framed.document.active_index)
    assert visited == [4, 3, 1, 0]


@pytest.mark.parametrize("delta, expected", [(+1, 3), (-1, 1), (+2, 4), (-2, 0)])
def test_a_hidden_active_layer_steps_to_the_frames_either_side(framed, delta, expected):
    select(framed, 2)
    assert framed.step_frame(delta)
    assert framed.document.active_index == expected


def test_stepping_needs_frame_view(framed):
    framed.set_frame_view(False)
    assert not framed.can_step_frames
    assert not framed.step_frame(+1)
    assert framed.document.active_index == 0


def test_stepping_needs_two_frames(framed):
    document = framed.document
    for index in (1, 3, 4):
        document.layers[index].visible = False
    framed.set_document(document)
    assert not framed.can_step_frames
    assert not framed.step_frame(+1)
    assert not framed.frame_prev_button.isEnabled()
    assert not framed.frame_next_button.isEnabled()
    assert framed.document.active_index == 0


def test_stepping_announces_the_active_layer_change(framed):
    seen = []
    framed.active_layer_changed.connect(lambda: seen.append(True))
    framed.frame_next_button.click()
    assert seen == [True]
    assert framed.document.active_index == 1


def test_frame_stepping_calls_select_layer_with_only_visible_targets(framed, monkeypatch):
    real_select = framed.select_layer
    targets = []

    def selecting(index):
        targets.append(index)
        real_select(index)

    monkeypatch.setattr(framed, "select_layer", selecting)
    for _ in range(4):
        assert framed.step_frame(1)

    assert targets == [1, 3, 4, 0]
    assert framed.document.active_index == 0
    assert framed.document.history.undo_items() == ()
    assert framed.document.history.is_clean


@pytest.mark.parametrize("route", ["row", "helper", "frame"])
def test_layer_selection_funnel_commits_old_delay_before_index_controls_and_signal(
    framed, monkeypatch, route
):
    document = framed.document
    select(framed, 1)
    events = []
    real_commit = framed.commit_pending_delay
    real_sync = framed._sync_controls

    def committing():
        events.append(("commit", document.active_index, document.layers[1].frame))
        real_commit()

    def syncing():
        events.append(("sync", document.active_index, document.layers[1].frame))
        real_sync()

    monkeypatch.setattr(framed, "commit_pending_delay", committing)
    monkeypatch.setattr(framed, "_sync_controls", syncing)
    framed.document_changed.connect(
        lambda: events.append(("edit", document.active_index, document.layers[1].frame))
    )
    framed.active_layer_changed.connect(
        lambda: events.append(
            ("active", document.active_index, framed.list.currentRow(),
             framed.frame_label.text(), framed.frame_delay.value())
        )
    )
    framed.commit_requested.connect(lambda: events.append(("tool commit",)))
    framed.frame_delay.setValue(310)

    if route == "row":
        framed.list.setCurrentRow(1)  # L3, with hidden L2 between it and L1.
    elif route == "helper":
        framed.select_layer(3)
    else:
        assert framed.step_frame(1)

    assert events == [
        ("commit", 1, FrameInfo(60)),
        ("edit", 1, FrameInfo(310)),
        ("sync", 3, FrameInfo(310)),
        ("active", 3, 1, "3 / 4", 80),
    ]
    assert document.layers[1].frame == FrameInfo(310)
    assert document.layers[3].frame == FrameInfo(80)
    assert [item.description for item in document.history.undo_items()] == ["Frame Delay"]
    document.history.undo(document)
    assert document.layers[1].frame == FrameInfo(60)
    assert document.active_index == 3


def test_same_row_selection_leaves_a_pending_delay_for_the_next_real_row_change(framed):
    document = framed.document
    framed.frame_delay.setValue(310)
    seen = []
    framed.active_layer_changed.connect(lambda: seen.append(True))

    framed.select_layer(0)

    assert seen == []
    assert document.layers[0].frame == FrameInfo(100)
    assert document.history.undo_items() == ()
    assert document.history.is_clean
    assert framed.frame_delay.value() == 310
    framed.select_layer(1)
    assert seen == [True]
    assert document.layers[0].frame == FrameInfo(310)
    assert document.layers[1].frame == FrameInfo(60)
    assert len(document.history.undo_items()) == 1


def test_select_layer_is_available_outside_frame_view_and_can_select_a_hidden_locked_layer(framed):
    document = framed.document
    document.layers[2].locked = True
    framed.set_frame_view(False)

    framed.select_layer(2)

    assert document.active_index == 2
    assert framed.list.currentRow() == 2
    assert framed.frame_label.text() == "skipped"
    assert framed.frame_delay.value() == 200
    assert document.history.undo_items() == ()
    assert document.history.is_clean


def test_the_label_and_delay_follow_the_active_layer(framed):
    assert framed.frame_label.text() == "1 / 4"
    assert framed.frame_delay.value() == 100
    framed.step_frame(+1)
    assert framed.frame_label.text() == "2 / 4"
    assert framed.frame_delay.value() == 60
    select(framed, 2)
    assert framed.frame_label.text() == "skipped"
    assert framed.frame_delay.value() == 200
    select(framed, 4)
    assert framed.frame_label.text() == "4 / 4"
    assert framed.frame_delay.value() == 40


def test_a_layer_with_no_delay_shows_the_codec_default(panel):
    from daubed.io.gif_doc import DEFAULT_DELAY_MS

    panel.set_document(animation(delays=(None, 60, None, None, None)))
    select(panel, 0)
    assert panel.frame_delay.value() == DEFAULT_DELAY_MS == 100


def test_a_delay_edit_is_one_undo_step_and_a_sync_is_none(panel):
    """L1 has no delay (shown as 100) and L3 one below the spin's range
    (shown as 10): a sync that read as an edit would store either."""
    framed = panel
    document = animation(delays=(100, None, 200, 0, 40))
    framed.set_document(document)
    framed.set_frame_view(True)
    for index in (1, 2, 3, 4, 0):
        select(framed, index)
    framed.set_frame_view(False)
    framed.set_frame_view(True)
    framed.set_document(document)
    assert list(document.history.undo_items()) == []

    for value in (110, 120, 130):
        framed.frame_delay.setValue(value)
    framed.frame_delay.editingFinished.emit()

    assert [item.description for item in document.history.undo_items()] == [
        "Frame Delay"
    ]
    assert document.layers[0].frame == FrameInfo(130)
    document.history.undo(document)
    assert document.layers[0].frame == FrameInfo(100)


@pytest.mark.parametrize("delays", [(100, 60), (0, 60), (None, 60)])
def test_focus_leaving_an_untouched_delay_records_nothing(panel, delays):
    """`editingFinished` fires on a bare focus-out too. A layer with no delay
    (shown as the default) or one below the spin's range (shown clamped) must
    not be rewritten by merely passing through."""
    document = indexed_document(2)
    for layer, delay in zip(document.layers, delays):
        layer.frame = None if delay is None else FrameInfo(delay)
    panel.set_document(document)
    select(panel, 0)
    panel.frame_delay.editingFinished.emit()
    assert list(document.history.undo_items()) == []
    assert document.layers[0].frame == (None if delays[0] is None else FrameInfo(delays[0]))


def test_a_delay_edit_makes_a_still_image_an_animation(panel):
    from daubed.core.frames import is_animation

    document = indexed_document(2)
    panel.set_document(document)
    assert not is_animation(document)
    panel.frame_delay.setValue(250)
    panel.frame_delay.editingFinished.emit()
    assert is_animation(document)
    assert document.active_layer.frame == FrameInfo(250)


def test_a_pending_delay_lands_on_the_layer_it_was_typed_for(framed):
    """Typed on L0, then another row picked before the spin let go."""
    document = framed.document
    framed.frame_delay.setValue(310)
    select(framed, 1)
    assert document.layers[0].frame == FrameInfo(310)
    assert document.layers[1].frame == FrameInfo(60)
    assert framed.frame_delay.value() == 60


def test_a_pending_delay_survives_a_rebuild_or_a_document_switch(framed):
    """The window hands the panel a document after every menu layer edit, an
    undo and a switch, none of which moves the spin's focus first."""
    document = framed.document
    framed.frame_delay.setValue(310)
    framed.set_document(animation())
    assert document.layers[0].frame == FrameInfo(310)
    assert [item.description for item in document.history.undo_items()] == [
        "Frame Delay"
    ]
    assert list(framed.document.history.undo_items()) == []


def test_the_delay_spin_matches_gif_units(panel):
    spin = panel.frame_delay
    assert (spin.minimum(), spin.maximum(), spin.singleStep()) == (10, 65530, 10)
    assert spin.suffix() == " ms"
    assert "10 ms" in spin.toolTip() and "GIF" in spin.toolTip()


def test_the_onion_button_reports_and_reflects_without_echo(framed):
    seen = []
    framed.onion_toggled.connect(seen.append)
    framed.onion_button.click()
    assert seen == [True]
    framed.set_onion_checked(False)
    assert not framed.onion_button.isChecked()
    assert seen == [True]


def test_the_play_button_reports_and_reflects_without_echo(framed):
    seen = []
    framed.play_toggled.connect(seen.append)
    framed.play_button.click()
    assert seen == [True]
    framed.set_play_checked(False)
    assert not framed.play_button.isChecked()
    assert seen == [True]


def test_the_play_button_needs_two_frames(framed):
    assert framed.play_button.isEnabled()
    document = framed.document
    for index in (1, 3, 4):
        document.layers[index].visible = False
    framed.set_document(document)
    assert not framed.play_button.isEnabled()


def test_the_frame_buttons_are_icon_only_and_keep_their_names(panel):
    for button, label in (
        (panel.frame_prev_button, "Previous Frame"),
        (panel.frame_next_button, "Next Frame"),
        (panel.onion_button, "Onion Skin"),
        (panel.play_button, "Play Animation"),
    ):
        assert button.toolButtonStyle() == Qt.ToolButtonIconOnly
        assert not button.icon().isNull()
        assert button.text() == label
        assert button.toolTip().startswith(f"{label}. ")


def test_the_frame_row_is_dead_with_nothing_open(panel):
    panel.set_frame_view(True)
    panel.set_document(None)
    for widget in (
        panel.frame_prev_button,
        panel.frame_next_button,
        panel.frame_delay,
        panel.onion_button,
        panel.play_button,
    ):
        assert not widget.isEnabled()
    assert panel.frame_label.text() == ""
    assert not panel.step_frame(+1)


def test_the_frame_row_sets_the_docks_floor_only_while_it_shows(qapp):
    """In Frame View the row's own minimum, plus the body's margins, is the
    dock's floor, derived by the layout rather than written down. With Frame
    View off the floor is back under the ordinary guard."""
    panel = LayersPanel()
    try:
        panel.set_document(animation())
        panel.show()
        panel.set_frame_view(True)
        qapp.processEvents()
        margins = panel.widget().layout().contentsMargins()
        row = panel.frame_row.minimumSizeHint().width()
        assert panel.minimumSizeHint().width() == row + margins.left() + margins.right()

        panel.set_frame_view(False)
        qapp.processEvents()
        assert panel.minimumSizeHint().width() <= NARROWEST_DOCK
    finally:
        panel.hide()
        panel.deleteLater()


#: `QLineEdit` insets its text by 2px on each side, inside its contents rect.
_LINE_EDIT_TEXT_INSET = 2 * 2


def _frame_row_at_its_floor(qapp) -> LayersPanel:
    """A shown panel in Frame View, squeezed to the narrowest it allows."""
    panel = LayersPanel()
    panel.set_document(animation())
    panel.set_frame_view(True)
    select(panel, 0)
    panel.show()
    qapp.processEvents()
    panel.resize(panel.minimumSizeHint().width(), 420)
    qapp.processEvents()
    assert panel.width() == panel.minimumSizeHint().width()
    return panel


def _assert_label_shows_whole(label) -> None:
    """The float advance, since the integer one rounds down past a glyph's
    tail, and the elided string the label's paint path would draw."""
    from PyQt5.QtGui import QFontMetricsF

    text = label.text()
    width = label.contentsRect().width()
    assert width >= QFontMetricsF(label.font(), label).horizontalAdvance(text), (
        text,
        width,
    )
    assert label.fontMetrics().elidedText(text, Qt.ElideRight, width) == text


def test_the_frame_label_shows_whole_at_the_docks_floor(qapp):
    """Rendered width against the text's advance: the label's `text()` is the
    full string even when paint elides it, so it proves nothing on its own.
    Two digits each side is the widest position reserved; "skipped" is on a
    hidden layer (L2)."""
    from daubed.ui.layers_panel import WIDEST_FRAME_POSITION

    panel = _frame_row_at_its_floor(qapp)
    try:
        assert panel.frame_label.text() == "1 / 4"
        _assert_label_shows_whole(panel.frame_label)
        select(panel, 2)
        qapp.processEvents()
        assert panel.frame_label.text() == "skipped"
        _assert_label_shows_whole(panel.frame_label)
        panel.frame_label.setText(WIDEST_FRAME_POSITION)
        qapp.processEvents()
        _assert_label_shows_whole(panel.frame_label)
    finally:
        panel.hide()
        panel.deleteLater()


def test_the_delay_spin_shows_its_longest_value_at_the_docks_floor(qapp):
    """A guard on the spin's default `Minimum` width policy, which floors it
    at its size hint. Its minimum size hint is narrower and clips the text."""
    panel = _frame_row_at_its_floor(qapp)
    try:
        spin = panel.frame_delay
        text = spin.textFromValue(spin.maximum()) + spin.suffix()
        assert text == "65530 ms"
        room = spin.lineEdit().contentsRect().width() - _LINE_EDIT_TEXT_INSET
        assert room >= spin.fontMetrics().horizontalAdvance(text)
    finally:
        panel.hide()
        panel.deleteLater()


def test_the_play_button_shows_whole_in_the_frame_row(qapp):
    panel = _frame_row_at_its_floor(qapp)
    try:
        button = panel.play_button
        assert button.isVisible()
        assert button.width() >= button.sizeHint().width()
        assert panel.frame_row.rect().contains(button.geometry())
    finally:
        panel.hide()
        panel.deleteLater()


def test_showing_the_frame_row_keeps_the_selected_row_in_view(panel, qapp):
    """The row takes its height from the list, so the list shrinks under a
    row selected at its bottom edge. That row must still be showing."""
    panel.set_document(animation(delays=(100,) * 12))
    panel.resize(250, 420)
    panel.show()
    qapp.processEvents()
    try:
        listing = panel.list
        viewport = listing.viewport().rect()
        row = max(
            r
            for r in range(listing.count())
            if viewport.contains(listing.visualItemRect(listing.item(r)))
        )
        listing.setCurrentRow(row)
        qapp.processEvents()

        panel.set_frame_view(True)
        qapp.processEvents()

        rect = listing.visualItemRect(listing.currentItem())
        viewport = listing.viewport().rect()
        assert viewport.contains(rect), f"{rect} is not inside {viewport}"
    finally:
        panel.hide()


def _row_in_view(listing, row: int) -> bool:
    return listing.viewport().rect().contains(listing.visualItemRect(listing.item(row)))


def _panel_with_a_scrolling_list(qapp) -> LayersPanel:
    panel = LayersPanel()
    panel.set_document(indexed_document(20))
    panel.resize(250, 420)
    panel.show()
    qapp.processEvents()
    assert panel.list.verticalScrollBar().maximum() > 0
    return panel


def test_shrinking_the_panel_keeps_a_showing_current_row_in_view(qapp):
    """A dragged dock edge, or anything else taking height from the list,
    must not carry a row the user could see out of view."""
    panel = _panel_with_a_scrolling_list(qapp)
    try:
        listing = panel.list
        row = max(r for r in range(listing.count()) if _row_in_view(listing, r))
        listing.setCurrentRow(row)
        qapp.processEvents()
        before = listing.viewport().height()

        panel.resize(250, 320)
        qapp.processEvents()

        assert listing.viewport().height() < before
        assert _row_in_view(listing, row)
    finally:
        panel.hide()
        panel.deleteLater()


def test_shrinking_the_panel_leaves_a_list_scrolled_away_from_its_row_alone(qapp):
    """The user scrolled the current row out of view on purpose, so a resize
    must not drag the list back to it."""
    panel = _panel_with_a_scrolling_list(qapp)
    try:
        listing = panel.list
        listing.setCurrentRow(0)
        bar = listing.verticalScrollBar()
        bar.setValue(bar.maximum())
        qapp.processEvents()
        assert not _row_in_view(listing, 0)
        value = bar.value()

        panel.resize(250, 320)
        qapp.processEvents()

        assert bar.value() == value
        assert not _row_in_view(listing, 0)
    finally:
        panel.hide()
        panel.deleteLater()


def test_a_long_frame_label_elides_rather_than_widening_the_row(framed, qapp):
    framed.show()
    qapp.processEvents()
    try:
        before = framed.frame_row.minimumSizeHint().width()
        framed.frame_label.setText("12345 / 67890")
        assert framed.frame_row.minimumSizeHint().width() == before
    finally:
        framed.hide()


# ----------------------------------------------------------------------
# The padlock at the right of each row
# ----------------------------------------------------------------------


def _show(panel, qapp, document) -> None:
    panel.set_document(document)
    panel.resize(260, 400)
    panel.show()
    qapp.processEvents()


def _slot(panel, row: int):
    from daubed.ui.layers_panel import lock_slot

    rect = panel.list.visualItemRect(panel.list.item(row))
    return lock_slot(rect, panel.list.style(), panel.list)


def test_a_padlock_click_locks_that_rows_layer_and_leaves_the_current_row(panel, qapp):
    """By uid, not the active layer, and like the visibility checkbox a click
    there never makes the row current. Each click is one undo step."""
    from PyQt5.QtTest import QTest

    from daubed.ui.layers_panel import _LOCKED_ROLE

    document = rgba_document(3)
    _show(panel, qapp, document)
    try:
        assert panel.list.currentRow() == 2 and document.active_index == 0
        notified = []
        panel.document_changed.connect(lambda: notified.append(True))
        viewport = panel.list.viewport()

        QTest.mouseClick(viewport, Qt.LeftButton, Qt.NoModifier, _slot(panel, 0).center())
        assert [layer.locked for layer in document.layers] == [False, False, True]
        assert panel.list.currentRow() == 2 and document.active_index == 0
        assert panel.list.item(0).data(_LOCKED_ROLE) is True
        assert [i.description for i in document.history.undo_items()] == ["Lock Layer"]
        assert notified == [True]

        QTest.mouseClick(viewport, Qt.LeftButton, Qt.NoModifier, _slot(panel, 0).center())
        assert document.layers[2].locked is False
        assert panel.list.item(0).data(_LOCKED_ROLE) is False
        assert [i.description for i in document.history.undo_items()] == [
            "Lock Layer",
            "Unlock Layer",
        ]
    finally:
        panel.hide()


def _double_click(widget, point) -> None:
    """The platform's own sequence: press, release, double-click, release.

    Not `QTest.mouseDClick`, which never opens this list's rename editor even
    on a name, so a test built on it passes whether or not the slot swallows
    the double-click. Every press here has its release.
    """
    from PyQt5.QtCore import QEvent, QPointF
    from PyQt5.QtGui import QMouseEvent
    from PyQt5.QtWidgets import QApplication

    for kind, held in (
        (QEvent.MouseButtonPress, Qt.LeftButton),
        (QEvent.MouseButtonRelease, Qt.NoButton),
        (QEvent.MouseButtonDblClick, Qt.LeftButton),
        (QEvent.MouseButtonRelease, Qt.NoButton),
    ):
        event = QMouseEvent(kind, QPointF(point), Qt.LeftButton, held, Qt.NoModifier)
        QApplication.sendEvent(widget, event)


def test_a_double_click_on_the_padlock_opens_no_rename_editor(panel, qapp):
    """The same double-click on a row's name does open the editor, which is
    what shows this test can see one at all. On the padlock it is one click:
    one lock, no editor.

    Revert: let `editorEvent` return False for a double-click in the slot.
    The double-click then reaches the list's rename trigger.
    """
    from PyQt5.QtCore import QPoint
    from PyQt5.QtTest import QTest
    from PyQt5.QtWidgets import QAbstractItemView, QApplication

    document = rgba_document(3)
    _show(panel, qapp, document)
    try:
        viewport = panel.list.viewport()
        _double_click(viewport, _slot(panel, 0).center())
        assert panel.list.state() != QAbstractItemView.EditingState
        assert document.layers[2].name == "R2"
        assert panel.list.item(0).text() == "R2"
        assert [i.description for i in document.history.undo_items()] == ["Lock Layer"]

        slot = _slot(panel, 1)
        _double_click(viewport, QPoint(slot.left() - 30, slot.center().y()))
        assert panel.list.state() == QAbstractItemView.EditingState
        QTest.keyClick(QApplication.focusWidget(), Qt.Key_Escape)
        assert panel.list.state() != QAbstractItemView.EditingState
        assert not QApplication.mouseButtons()
    finally:
        panel.hide()


@pytest.mark.parametrize("box", [THUMBNAILS_OFF, MAX_THUMBNAIL_BOX])
def test_renaming_to_a_long_name_edits_across_the_row_and_elides_after(panel, qapp, box):
    """The editor runs to the row's right edge, which ends at the viewport;
    once committed the long name elides there rather than widening the rows.

    Revert: drop the delegate's zero-width `sizeHint`. The row grows to the
    name, so the list scrolls sideways and the editor runs past the viewport.
    """
    from PyQt5.QtCore import QPoint
    from PyQt5.QtTest import QTest
    from PyQt5.QtWidgets import QAbstractItemView, QApplication

    long_name = ("A rather long layer name " * 4).strip()
    document = rgba_document(3)
    panel.set_thumbnail_box(box)
    _show(panel, qapp, document)
    viewport = panel.list.viewport()

    def open_editor():
        slot = _slot(panel, 0)
        _double_click(viewport, QPoint(slot.left() - 30, slot.center().y()))
        assert panel.list.state() == QAbstractItemView.EditingState
        editor = QApplication.focusWidget()
        row = panel.list.visualItemRect(panel.list.item(0))
        assert editor.geometry().right() == row.right()
        assert row.right() < viewport.width()
        return editor

    try:
        editor = open_editor()
        editor.setText(long_name)
        QTest.keyClick(editor, Qt.Key_Return)
        qapp.processEvents()
        assert panel.list.state() != QAbstractItemView.EditingState
        assert document.layers[2].name == long_name
        assert panel.list.item(0).text() == long_name
        assert panel.list.horizontalScrollBar().maximum() == 0
        for row in range(panel.list.count()):
            assert panel.list.visualItemRect(panel.list.item(row)).right() < viewport.width()

        QTest.keyClick(open_editor(), Qt.Key_Escape)
        assert not QApplication.mouseButtons()
    finally:
        panel.hide()


def _slot_pixels(panel, qapp, name: str, locked: bool):
    document = rgba_document(1)
    commands.set_layer_field(document, 0, "name", name)
    commands.set_layer_field(document, 0, "locked", locked)
    _show(panel, qapp, document)
    slot = _slot(panel, 0)
    image = panel.list.viewport().grab().toImage()
    pixels = [
        [image.pixel(x, y) & 0xFFFFFF for x in range(slot.left(), slot.right() + 1)]
        for y in range(slot.top(), slot.bottom() + 1)
    ]
    return pixels, image, slot


def test_the_padlock_is_painted_by_lock_state_alone_under_the_rows_highlight(panel, qapp):
    """Measured on the grabbed pixels. The slot changes with the lock and not
    with the name, so no name ink lands in it; and on the selected row the
    slot's backdrop is the row's highlight, not the list's base.

    Revert: drop the full-row `PE_PanelItemViewItem` draw from the delegate's
    `paint`. The slot's backdrop falls back to the list's base colour.
    """
    from PyQt5.QtGui import QPalette

    try:
        long_locked, image, slot = _slot_pixels(panel, qapp, "A rather long layer name " * 4, True)
        assert panel.list.currentRow() == 0
        backdrop = image.pixel(slot.left() + 1, slot.top() + 1) & 0xFFFFFF
        # The row's own left edge, under the checkbox: the full-row highlight.
        row_edge = image.pixel(1, slot.top() + 1) & 0xFFFFFF
        base = panel.list.palette().color(QPalette.Base).rgb() & 0xFFFFFF
        assert backdrop == row_edge
        assert backdrop != base

        short_locked, _, _ = _slot_pixels(panel, qapp, "L", True)
        unlocked, _, _ = _slot_pixels(panel, qapp, "A rather long layer name " * 4, False)
        assert long_locked == short_locked
        assert long_locked != unlocked
    finally:
        panel.hide()


def test_selected_lock_slot_requests_highlight_without_reenabling_unlocked_icon(
    panel, qapp, monkeypatch
):
    from PyQt5.QtGui import QIcon

    from daubed.ui import icons

    seen = []
    original = icons.provider().surface_icon

    def record(name, face, active_face=None, **kwargs):
        icon = original(name, face, active_face, **kwargs)
        if name not in ('layer-lock', 'layer-unlock'):
            return icon

        class Observed(QIcon):
            def paint(self, painter, rect, alignment, mode):
                seen.append((name, face.rgb(), mode))
                super().paint(painter, rect, alignment, mode)

        return Observed(icon)

    monkeypatch.setattr(icons.provider(), 'surface_icon', record)
    try:
        for locked, name, mode in ((True, 'layer-lock', QIcon.Normal),
                                   (False, 'layer-unlock', QIcon.Disabled)):
            _slot_pixels(panel, qapp, 'Layer', locked)
            assert seen[-1] == (name, panel.list.palette().highlight().color().rgb(), mode)
    finally:
        panel.hide()


def test_the_padlock_costs_the_dock_no_width(panel, qapp):
    """Guard: the delegate still asks for no width, so a locked row with a long
    name leaves the panel's minimum exactly where an unlocked short one does."""

    def minimum(document) -> int:
        panel.set_document(document)
        layout = panel.widget().layout()
        layout.invalidate()
        layout.activate()
        return panel.minimumSizeHint().width()

    plain = minimum(rgba_document(2))
    document = rgba_document(2)
    commands.set_layer_field(document, 1, "name", "A rather long layer name " * 4)
    commands.set_layer_field(document, 1, "locked", True)
    assert minimum(document) == plain
    assert plain <= NARROWEST_DOCK


def test_the_padlock_tooltip_says_what_a_click_will_do(panel, qapp, monkeypatch):
    from PyQt5.QtCore import QEvent
    from PyQt5.QtGui import QHelpEvent
    from PyQt5.QtTest import QTest
    from PyQt5.QtWidgets import QApplication, QToolTip

    from daubed.ui.layers_panel import LOCKED_TIP, UNLOCKED_TIP

    shown = []
    monkeypatch.setattr(QToolTip, "showText", lambda _pos, text, *_rest: shown.append(text))
    _show(panel, qapp, rgba_document(2))
    try:
        viewport = panel.list.viewport()
        centre = _slot(panel, 0).center()

        def hover():
            QApplication.sendEvent(
                viewport, QHelpEvent(QEvent.ToolTip, centre, viewport.mapToGlobal(centre))
            )

        hover()
        QTest.mouseClick(viewport, Qt.LeftButton, Qt.NoModifier, centre)
        hover()
        assert shown == [UNLOCKED_TIP, LOCKED_TIP]
    finally:
        panel.hide()


# ----------------------------------------------------------------------
# Selecting several layers
# ----------------------------------------------------------------------


def _row_of(panel, index: int):
    return panel.list.item(panel._row_for(index))


def _name_point(panel, index: int):
    """A point on the row's name, clear of its checkbox and its padlock."""
    from PyQt5.QtCore import QPoint

    slot = _slot(panel, panel._row_for(index))
    return QPoint(slot.left() - 30, slot.center().y())


def _checkbox_point(panel, index: int):
    """The centre of the row's checkbox, found the way the style lays it out."""
    from PyQt5.QtWidgets import QStyle

    listing = panel.list
    cell = listing.model().index(panel._row_for(index), 0)
    option = listing.viewOptions()
    option.rect = listing.visualRect(cell)
    delegate = listing.itemDelegate()
    option = delegate._content(option, cell)
    delegate.initStyleOption(option, cell)
    rect = listing.style().subElementRect(
        QStyle.SE_ItemViewItemCheckIndicator, option, listing
    )
    assert not rect.isEmpty()
    return rect.center()


def _mouse(panel, kind, point, modifiers=Qt.NoModifier, held=None) -> None:
    """One mouse event on the list's viewport with the left button: held
    from the press until its release unless `held` says otherwise. Sent
    directly, so the buttons and the modifiers are exactly these, and no
    press is ever left held."""
    from PyQt5.QtCore import QEvent, QPointF
    from PyQt5.QtGui import QMouseEvent
    from PyQt5.QtWidgets import QApplication

    if held is None:
        held = Qt.NoButton if kind == QEvent.MouseButtonRelease else Qt.LeftButton
    button = Qt.NoButton if kind == QEvent.MouseMove else Qt.LeftButton
    event = QMouseEvent(kind, QPointF(point), button, held, modifiers)
    QApplication.sendEvent(panel.list.viewport(), event)


def _click(panel, point, modifiers=Qt.NoModifier) -> None:
    from PyQt5.QtCore import QEvent

    _mouse(panel, QEvent.MouseButtonPress, point, modifiers)
    _mouse(panel, QEvent.MouseButtonRelease, point, modifiers)


def ctrl_select(panel, *indices: int) -> None:
    """Add these model layers to the selection through the panel's own input
    seam, as a Ctrl+click on each row does."""
    from daubed.ui.layers_panel import SELECT_TOGGLE

    for index in indices:
        uid = panel.document.layers[index].uid
        panel.list.selectRequested.emit(uid, SELECT_TOGGLE)


def selected_rows(panel) -> list[int]:
    return sorted(cell.row() for cell in panel.list.selectionModel().selectedRows())


def member_rows(panel) -> list[int]:
    return sorted(panel._row_for(index) for index in panel.selected_indices())


@pytest.mark.parametrize(
    "modifiers, expected",
    [
        (Qt.ControlModifier, [1, 3]),
        (Qt.ShiftModifier, [1, 2, 3]),
        (Qt.ControlModifier | Qt.ShiftModifier, [0, 1, 2, 3]),
    ],
)
def test_ctrl_and_shift_presses_select_rows_and_leave_the_active_one(
    panel, qapp, modifiers, expected
):
    """Ctrl toggles, Shift selects the range from the active row and
    replaces the rest, Ctrl+Shift adds the range. The active row never moves."""
    document = rgba_document(5)
    document.active_index = 3
    _show(panel, qapp, document)
    try:
        ctrl_select(panel, 0)
        _click(panel, _name_point(panel, 1), modifiers)
        if modifiers == Qt.ControlModifier:
            # Toggled back out again, then the click above put 1 in.
            ctrl_select(panel, 0)
        assert panel.selected_indices() == expected
        assert document.active_index == 3
        assert panel.list.currentRow() == panel._row_for(3)
        assert selected_rows(panel) == member_rows(panel)
        assert not document.history.undo_items()
    finally:
        panel.hide()


def test_ctrl_on_the_active_row_does_nothing(panel, qapp):
    document = rgba_document(3)
    _show(panel, qapp, document)
    try:
        ctrl_select(panel, 2)
        _click(panel, _name_point(panel, 0), Qt.ControlModifier)
        assert panel.selected_indices() == [0, 2]
        assert document.active_index == 0
    finally:
        panel.hide()


# Control: reverted by dropping the `_modified_press` swallowing from
# `mouseMoveEvent`; the jitter then makes row 1 current and active, red.
def test_a_ctrl_click_with_jitter_leaves_the_active_layer(panel, qapp):
    """The base class moves the current row to whatever a held button
    crosses, whatever `selectionCommand` says."""
    from PyQt5.QtCore import QEvent, QPoint

    document = rgba_document(3)
    _show(panel, qapp, document)
    try:
        point = _name_point(panel, 1)
        _mouse(panel, QEvent.MouseButtonPress, point, Qt.ControlModifier)
        _mouse(panel, QEvent.MouseMove, point + QPoint(1, 1), Qt.ControlModifier)
        _mouse(panel, QEvent.MouseButtonRelease, point + QPoint(1, 1), Qt.ControlModifier)
        assert document.active_index == 0
        assert panel.selected_indices() == [0, 1]
        # A later move with no button held is the base class's again.
        _mouse(panel, QEvent.MouseMove, point, held=Qt.NoButton)
        assert document.active_index == 0
    finally:
        panel.hide()


def test_a_press_after_a_lost_modified_release_is_the_base_classes(panel, qapp):
    """A Ctrl press whose release went elsewhere must not swallow the next
    plain click's release, which is when a checkbox toggles."""
    from PyQt5.QtCore import QEvent

    document = rgba_document(3)
    _show(panel, qapp, document)
    try:
        _mouse(panel, QEvent.MouseButtonPress, _name_point(panel, 1), Qt.ControlModifier)
        _click(panel, _checkbox_point(panel, 2))
        assert [layer.visible for layer in document.layers] == [True, True, False]
    finally:
        panel.hide()


def test_a_ctrl_double_click_opens_no_rename_editor(panel, qapp):
    """The double-click is one more Ctrl press: in, then out again."""
    from PyQt5.QtCore import QEvent
    from PyQt5.QtWidgets import QAbstractItemView

    document = rgba_document(3)
    _show(panel, qapp, document)
    try:
        point = _name_point(panel, 1)
        for kind in (
            QEvent.MouseButtonPress,
            QEvent.MouseButtonRelease,
            QEvent.MouseButtonDblClick,
            QEvent.MouseButtonRelease,
        ):
            _mouse(panel, kind, point, Qt.ControlModifier)
        assert panel.list.state() != QAbstractItemView.EditingState
        assert panel.selected_indices() == [0]
        assert document.active_index == 0
    finally:
        panel.hide()


# Control: reverted by removing the `plainPressed` emit; a plain click on the
# already-active row then fires no row change and the selection stays, red.
def test_a_plain_click_on_the_active_row_collapses_a_multi_selection(panel, qapp):
    document = rgba_document(3)
    _show(panel, qapp, document)
    try:
        ctrl_select(panel, 1, 2)
        _click(panel, _name_point(panel, 0))
        assert panel.selected_indices() == [0]
        assert selected_rows(panel) == [panel._row_for(0)]
    finally:
        panel.hide()


# Control: reverted by emitting `plainPressed` before the base press with a
# selection that keeps the active layer too (the strip's form); the click
# then leaves two rows selected, red.
def test_a_plain_click_on_a_member_collapses_to_exactly_that_row(panel, qapp):
    document = rgba_document(3)
    _show(panel, qapp, document)
    try:
        ctrl_select(panel, 1, 2)
        _click(panel, _name_point(panel, 1))
        assert document.active_index == 1
        assert panel.selected_indices() == [1]
        assert selected_rows(panel) == [panel._row_for(1)]
    finally:
        panel.hide()


# Control: reverted by removing the `selectionCommand` override; the second
# move inside row 0 then repaints rows 0..2 as selected, red.
def test_a_plain_drag_leaves_qts_selection_showing_the_members(panel, qapp):
    from PyQt5.QtCore import QEvent, QPoint

    document = rgba_document(3)
    _show(panel, qapp, document)
    try:
        _mouse(panel, QEvent.MouseButtonPress, _name_point(panel, 0))
        top = _name_point(panel, 2)
        _mouse(panel, QEvent.MouseMove, top)
        _mouse(panel, QEvent.MouseMove, top + QPoint(3, 0))
        _mouse(panel, QEvent.MouseButtonRelease, top + QPoint(3, 0))
        assert document.active_index == 2
        assert panel.selected_indices() == [2]
        assert selected_rows(panel) == member_rows(panel) == [0]
    finally:
        panel.hide()


def test_ctrl_a_in_the_list_selects_nothing(panel, qapp):
    from PyQt5.QtTest import QTest

    document = rgba_document(3)
    _show(panel, qapp, document)
    try:
        QTest.keyClick(panel.list, Qt.Key_A, Qt.ControlModifier)
        assert panel.selected_indices() == [0]
        assert selected_rows(panel) == member_rows(panel)
    finally:
        panel.hide()


# Control: reverted by dropping the checkbox test from the list's
# `mousePressEvent`; the Ctrl press then toggles membership and its release
# never reaches the checkbox, red.
@pytest.mark.parametrize("modifiers", [Qt.NoModifier, Qt.ControlModifier, Qt.ShiftModifier])
def test_checkbox_and_padlock_clicks_never_change_the_selection(
    panel, qapp, modifiers
):
    """Whatever the modifiers. On a row outside the selection the click
    changes that row's layer alone, and the current row stays put."""
    document = rgba_document(4)
    _show(panel, qapp, document)
    try:
        ctrl_select(panel, 1)
        _click(panel, _checkbox_point(panel, 3), modifiers)
        assert [layer.visible for layer in document.layers] == [True, True, True, False]
        _click(panel, _slot(panel, panel._row_for(2)).center(), modifiers)
        assert [layer.locked for layer in document.layers] == [False, False, True, False]
        assert panel.selected_indices() == [0, 1]
        assert document.active_index == 0
        assert panel.list.currentRow() == panel._row_for(0)
        assert len(document.history.undo_items()) == 2
    finally:
        panel.hide()


def test_a_checkbox_on_a_member_sets_every_member_in_one_undo_step(panel, qapp):
    """The clicked row's new state goes to every member, here from a
    mixed start, and the other rows' checkboxes follow without a rebuild."""
    document = rgba_document(4)
    commands.set_layer_field(document, 2, "visible", False)
    document.history.clear()
    _show(panel, qapp, document)
    try:
        ctrl_select(panel, 2, 3)
        first = panel.list.item(0)
        _click(panel, _checkbox_point(panel, 3))
        assert [layer.visible for layer in document.layers] == [False, True, False, False]
        assert panel.list.item(0) is first  # synced in place
        for index in range(4):
            expected = Qt.Checked if document.layers[index].visible else Qt.Unchecked
            assert _row_of(panel, index).checkState() == expected
        assert len(document.history.undo_items()) == 1
        assert panel.selected_indices() == [0, 2, 3]

        document.history.undo(document)
        assert [layer.visible for layer in document.layers] == [True, True, False, True]
    finally:
        panel.hide()


def test_a_padlock_on_a_member_locks_every_member_in_one_undo_step(panel, qapp):
    from daubed.ui.layers_panel import _LOCKED_ROLE

    document = rgba_document(4)
    _show(panel, qapp, document)
    try:
        ctrl_select(panel, 2)
        _click(panel, _slot(panel, panel._row_for(2)).center())
        assert [layer.locked for layer in document.layers] == [True, False, True, False]
        assert [_row_of(panel, i).data(_LOCKED_ROLE) for i in range(4)] == [
            True, False, True, False
        ]
        assert [i.description for i in document.history.undo_items()] == ["Lock Layers"]
        assert panel.selected_indices() == [0, 2]
    finally:
        panel.hide()


def test_a_padlock_that_locks_one_member_is_labelled_singular(panel, qapp):
    document = rgba_document(3)
    commands.set_layer_field(document, 2, "locked", True)
    document.history.clear()
    _show(panel, qapp, document)
    try:
        ctrl_select(panel, 2)
        _click(panel, _slot(panel, panel._row_for(0)).center())
        assert [layer.locked for layer in document.layers] == [True, False, True]
        assert [i.description for i in document.history.undo_items()] == ["Lock Layer"]
    finally:
        panel.hide()


def test_unticking_a_non_member_changes_that_row_only(panel):
    document = rgba_document(3)
    panel.set_document(document)
    ctrl_select(panel, 1)
    _row_of(panel, 2).setCheckState(Qt.Unchecked)
    assert [layer.visible for layer in document.layers] == [True, True, False]
    assert len(document.history.undo_items()) == 1


# Control: reverted by spreading visibility on every `itemChanged` from a
# member, not only when the check differs; the rename then shows the hidden
# member, red.
def test_renaming_a_member_leaves_the_other_members_visibility_alone(panel):
    document = rgba_document(3)
    commands.set_layer_field(document, 1, "visible", False)
    panel.set_document(document)
    ctrl_select(panel, 1, 2)
    _row_of(panel, 0).setText("Renamed")
    assert document.layers[0].name == "Renamed"
    assert [layer.visible for layer in document.layers] == [True, False, True]


def test_an_opacity_drag_over_three_members_is_one_undo_step(panel):
    document = rgba_document(4)
    commands.set_layer_field(document, 2, "opacity", 0.9)
    document.history.clear()
    panel.set_document(document)
    ctrl_select(panel, 2, 3)

    # The first tick moves only the members not already at 0.9.
    _drag(panel, [90, 80, 70])
    assert [layer.opacity for layer in document.layers] == [0.7, 1.0, 0.7, 0.7]
    assert len(document.history.undo_items()) == 1
    document.history.undo(document)
    assert [layer.opacity for layer in document.layers] == [1.0, 1.0, 0.9, 1.0]


def test_an_opacity_drag_back_to_the_start_over_members_leaves_no_undo_step(panel):
    document = rgba_document(3)
    panel.set_document(document)
    ctrl_select(panel, 1, 2)
    _drag(panel, [90, 70, 100])
    assert document.history.undo_items() == ()
    assert [layer.opacity for layer in document.layers] == [1.0, 1.0, 1.0]


def test_a_member_dragged_back_to_its_start_leaves_the_undo_step(panel):
    """An unchanged child would cost the undo its per-layer redraw."""
    from daubed.core.history.parametric import ParametricItem

    document = rgba_document(3)
    commands.set_layer_field(document, 2, "opacity", 0.99)
    document.history.clear()
    panel.set_document(document)
    ctrl_select(panel, 2)

    _drag(panel, [99, 98, 100])
    (item,) = document.history.undo_items()
    assert isinstance(item, ParametricItem)
    assert item.layer_uid == document.layers[2].uid
    document.history.undo(document)
    assert [layer.opacity for layer in document.layers] == [1.0, 1.0, 0.99]


def test_a_new_document_does_not_announce_a_selection_change(panel):
    """Whoever hands the document out announces it, once every panel has it."""
    emitted = []
    panel.layer_selection_changed.connect(lambda: emitted.append(1))
    panel.set_document(rgba_document(3))
    panel.set_document(rgba_document(3))
    assert emitted == []
    ctrl_select(panel, 2)
    assert emitted == [1]


def test_blend_sets_every_member_in_one_undo_step(panel):
    document = rgba_document(3)
    panel.set_document(document)
    ctrl_select(panel, 2)
    panel.blend.setCurrentIndex(panel.blend.findData(BlendMode.MULTIPLY))
    assert [layer.blend_mode for layer in document.layers] == [
        BlendMode.MULTIPLY, BlendMode.NORMAL, BlendMode.MULTIPLY
    ]
    assert len(document.history.undo_items()) == 1


def test_a_programmatic_activation_keeps_a_member_and_collapses_otherwise(panel):
    """Select Layer Above, a frame step: the strip's Ctrl+Tab rule."""
    document = rgba_document(4)
    panel.set_document(document)
    ctrl_select(panel, 1)
    panel.select_layer(1)
    assert document.active_index == 1
    assert panel.selected_indices() == [0, 1]
    panel.select_layer(3)
    assert panel.selected_indices() == [3]
    panel.select_layer(1)
    assert panel.selected_indices() == [1]
    assert selected_rows(panel) == member_rows(panel)


def test_switching_documents_clears_and_an_edit_elsewhere_prunes(panel):
    document = rgba_document(4)
    panel.set_document(document)
    ctrl_select(panel, 2, 3)

    # A menu edit: the window records it, then hands the same document back.
    commands.remove_layer(document, 3)
    panel.set_document(document)
    assert panel.selected_indices() == [0, 2]
    document.history.undo(document)
    panel.set_document(document)
    assert panel.selected_indices() == [0, 2]
    assert selected_rows(panel) == member_rows(panel)

    panel.set_document(rgba_document(2))
    panel.set_document(document)
    assert panel.selected_indices() == [document.active_index]


def test_an_undo_after_add_does_not_bring_back_the_old_selection(panel):
    document = rgba_document(3)
    panel.set_document(document)
    ctrl_select(panel, 1, 2)
    panel.add_layer()
    assert panel.selected_indices() == [document.active_index]
    document.history.undo(document)
    panel.set_document(document)
    assert document.active_index == 0
    assert panel.selected_indices() == [0]


def test_a_ctrl_click_regates_the_buttons_and_counts_in_their_tips(panel, qapp):
    """Raise greys only when no member could rise, Delete with every layer
    selected; each tip says why. Merge stays live while several are selected,
    since it then merges the selection."""
    from daubed.ui import layers_panel as module

    document = rgba_document(3)
    document.active_index = 2
    _show(panel, qapp, document)
    try:
        assert not panel.raise_button.isEnabled()
        assert panel.merge_button.isEnabled()
        _click(panel, _name_point(panel, 0), Qt.ControlModifier)
        assert panel.selected_indices() == [0, 2]
        assert panel.raise_button.isEnabled()  # the bottom member can rise
        assert panel.merge_button.isEnabled()
        assert panel.merge_button.statusTip() == module.MERGE_MANY_TIP.format(count=2)
        assert panel.raise_button.statusTip() == module.RAISE_MANY_TIP.format(count=2)
        assert panel.delete_button.isEnabled()
        for button in (panel.raise_button, panel.delete_button, panel.merge_button):
            assert button.statusTip() in button.toolTip()

        _click(panel, _name_point(panel, 1), Qt.ControlModifier)
        assert not panel.raise_button.isEnabled()  # a block pressed to the top
        assert not panel.lower_button.isEnabled()
        assert not panel.delete_button.isEnabled()
        assert panel.delete_button.statusTip() == module.DELETE_ALL_TIP

        _click(panel, _name_point(panel, 2))
        assert panel.merge_button.isEnabled()
        assert panel.raise_button.statusTip() == module.RAISE_TIP
        assert panel.merge_button.statusTip() == module.MERGE_TIP
    finally:
        panel.hide()


def test_the_selection_signal_fires_on_a_change_and_not_on_a_quiet_rebuild(panel):
    """And only once the buttons already show the change, which is what a
    window gating its menu from this signal reads."""
    document = rgba_document(3)
    panel.set_document(document)
    fired = []
    panel.layer_selection_changed.connect(
        lambda: fired.append((panel.selected_indices(), panel.merge_button.isEnabled()))
    )
    ctrl_select(panel, 2)
    panel.set_document(document)
    panel.select_layer(1)
    panel.select_layer(0)
    assert fired == [([0, 2], True), ([1], True), ([0], False)]


def test_the_arrow_keys_still_move_the_active_layer(panel, qapp):
    """`selectionCommand` answers NoUpdate to keys too; the list moves its
    current row on one only because the style allows movement without a
    selection update, which the program's pinned Fusion style does."""
    from PyQt5.QtTest import QTest

    document = rgba_document(3)
    _show(panel, qapp, document)
    try:
        ctrl_select(panel, 2)
        QTest.keyClick(panel.list, Qt.Key_Up)
        assert document.active_index == 1
        assert panel.selected_indices() == [1]
        QTest.keyClick(panel.list, Qt.Key_Down)
        assert document.active_index == 0
        assert selected_rows(panel) == member_rows(panel)
    finally:
        panel.hide()


def test_delete_removes_every_member_in_one_undo_step(panel):
    document = rgba_document(4)
    kept = [document.layers[1], document.layers[3]]
    panel.set_document(document)
    ctrl_select(panel, 2)
    seen = _record_layer_count_at_commit_request(panel, document)
    notified = []
    panel.document_changed.connect(lambda: notified.append(True))

    panel.delete_layer()
    assert document.layers == kept
    assert seen == [4] and notified == [True]
    assert len(document.history.undo_items()) == 1
    assert panel.selected_indices() == [document.active_index]
    assert row_labels(panel) == ["R3", "R1"]
    document.validate()


def test_delete_with_every_layer_selected_is_inert_and_asks_for_no_commit(panel):
    document = rgba_document(2)
    panel.set_document(document)
    ctrl_select(panel, 1)
    seen = _record_layer_count_at_commit_request(panel, document)
    panel.delete_layer()
    assert panel.delete_selected() is False
    assert len(document.layers) == 2
    assert seen == []


def test_duplicate_selects_the_copies_with_the_active_layers_copy_active(panel):
    document = rgba_document(3)
    sources = [document.layers[0], document.layers[2]]
    panel.set_document(document)
    ctrl_select(panel, 2)
    seen = _record_layer_count_at_commit_request(panel, document)

    panel.duplicate_layer()
    assert seen == [3]
    assert len(document.history.undo_items()) == 1
    copies = [document.layers[index] for index in panel.selected_indices()]
    for copy, source in zip(copies, sources, strict=True):
        assert copy is not source
        assert np.array_equal(copy.pixels, source.pixels)
        assert document.layers.index(copy) == document.layers.index(source) + 1
    assert document.active_layer is copies[0]
    assert selected_rows(panel) == member_rows(panel)


def test_raise_moves_every_member_and_keeps_them_selected(panel):
    document = rgba_document(4)
    panel.set_document(document)
    ctrl_select(panel, 2)
    moving = [document.layers[0], document.layers[2]]

    panel.raise_layer()
    assert [document.layers[1], document.layers[3]] == moving
    assert len(document.history.undo_items()) == 1
    assert panel.selected_indices() == [1, 3]
    assert document.active_layer is moving[0]
    assert panel.move_selected("top") is True
    assert panel.selected_indices() == [2, 3]
    assert panel.can_move_selected("top") is False
    assert panel.move_selected("top") is False


def test_merge_down_is_inert_while_several_are_selected(panel):
    document = rgba_document(3)
    document.active_index = 2
    panel.set_document(document)
    ctrl_select(panel, 1)
    seen = _record_layer_count_at_commit_request(panel, document)
    panel.merge_down()
    assert len(document.layers) == 3
    assert seen == []


def _frame_pixels(panel, qapp, indices) -> dict[int, int]:
    """The pixel just inside each row's top edge, beside its padlock."""
    qapp.processEvents()
    image = panel.list.viewport().grab().toImage()
    pixels = {}
    for index in indices:
        rect = panel.list.visualItemRect(_row_of(panel, index))
        x = _slot(panel, panel._row_for(index)).left() - 4
        pixels[index] = image.pixel(x, rect.top()) & 0xFFFFFF
    return pixels


def _highlighted_text(panel) -> set[int]:
    from PyQt5.QtGui import QPalette

    palette = panel.list.palette()
    return {
        palette.color(group, QPalette.HighlightedText).rgb() & 0xFFFFFF
        for group in (QPalette.Active, QPalette.Inactive)
    }


# Control: reverted by framing the active row for a lone selection too; the
# lone row's pixel then turns the frame colour, red.
def test_the_active_row_is_framed_only_while_several_are_selected(panel, qapp):
    """Measured on the grabbed pixels: the active row's top edge carries the
    highlighted-text colour while several rows share the highlight, another
    selected row's does not, and a lone selection looks as it always did."""
    document = rgba_document(3)
    document.active_index = 1
    _show(panel, qapp, document)
    frame = _highlighted_text(panel)
    try:
        lone = _frame_pixels(panel, qapp, [1])
        assert lone[1] not in frame

        ctrl_select(panel, 2)
        multi = _frame_pixels(panel, qapp, [1, 2])
        assert multi[1] in frame
        assert multi[2] not in frame
        # Inside the row: the member row above keeps its highlight at its foot.
        image = panel.list.viewport().grab().toImage()
        above = panel.list.visualItemRect(_row_of(panel, 2))
        assert image.pixel(above.center().x(), above.bottom()) & 0xFFFFFF not in frame

        _click(panel, _name_point(panel, 1))
        assert _frame_pixels(panel, qapp, [1])[1] == lone[1]
    finally:
        panel.hide()


# Control: reverted by routing the window's `FieldsDamage` branch to a plain
# invalidate(), or by `GroupItem.damage` claiming None; the three-layer toggle
# then recomposites the whole canvas, red.
def test_a_three_layer_visibility_toggle_redraws_only_their_coverage(window):
    """The claim an Opacity drag over several layers makes on every tick.
    Each layer's coverage is redrawn, nothing else, and the display is right."""
    from daubed.core.geometry import Rect
    from tests.display_oracle import assert_display_matches

    blocks = [Rect(10, 10, 20, 20), Rect(150, 30, 20, 20), Rect(250, 160, 20, 20)]
    base = Layer(pixels=np.full((200, 300, 4), 90, dtype=np.uint8), name="Under")
    layers = [base]
    for number, block in enumerate(blocks):
        pixels = np.zeros((200, 300, 4), dtype=np.uint8)
        pixels[block.slices()] = (200, 40 * number, 10, 255)
        layers.append(Layer(pixels=pixels, name=f"Block {number}"))
    document = Document(size=Size(300, 200), kind=PixelKind.RGBA8, layers=layers)
    document.active_index = 1
    window._adopt_document(document, None)
    panel = window.layers_panel
    ctrl_select(panel, 2, 3)

    def by_place(rects):
        return sorted(rects, key=lambda r: (r.x, r.y))

    rects = _composited_rects(window, lambda: _row_of(panel, 1).setCheckState(Qt.Unchecked))
    assert [layer.visible for layer in document.layers] == [True, False, False, False]
    assert by_place(rects) == blocks
    assert_display_matches(window.canvas._item._compositor._buffer.array, document)

    # Undo reaches the same claim through the history path, not the panel's.
    rects = _composited_rects(window, window.undo)
    assert all(layer.visible for layer in document.layers)
    assert by_place(rects) == blocks
    assert_display_matches(window.canvas._item._compositor._buffer.array, document)


def test_the_merge_button_merges_a_selection_in_one_step(panel):
    """Several selected, the Merge button merges them and says so. Revert:
    drop the slot's `document_changed` emit; the window never hears of it."""
    document = rgba_document(4)
    panel.set_document(document)
    panel.select_layer(1)
    ctrl_select(panel, 2, 3)
    changed = []
    panel.document_changed.connect(lambda: changed.append(True))
    bottom = document.layers[1]

    panel.merge_button.click()

    assert len(document.layers) == 2
    assert len(document.history.undo_items()) == 1
    assert document.layers[1].name == bottom.name
    assert panel.selected_indices() == [1]
    assert changed == [True]


def _layer_group_doc(indexed=False):
    doc = indexed_document(4) if indexed else rgba_document(4)
    commands.group_layers(doc, [("layer", layer.uid) for layer in doc.layers[1:3]], name="Shading")
    group = doc.active_group
    doc.active_group = None
    doc.active_index = 3
    doc.history.clear()
    return doc, group


def _group_click(panel, row, *, disclosure=False, modifiers=Qt.NoModifier):
    from PyQt5.QtCore import QPoint
    from PyQt5.QtWidgets import QStyle

    item = panel.list.item(row)
    panel.list.scrollToItem(item)
    rect = panel.list.visualItemRect(item)
    # The root folder's disclosure has its own column. Other clicks go past
    # the disclosure and visibility regions, not through the selection seam.
    step = panel.list.style().pixelMetric(QStyle.PM_TreeViewIndentation)
    x = rect.left() + step // 2 if disclosure else rect.center().x()
    _click(panel, QPoint(x, rect.center().y()), modifiers)


def test_layer_group_rows_follow_display_order_and_indent(panel, qapp):
    from PyQt5.QtWidgets import QStyle

    from daubed.ui.layers_panel import _DEPTH_ROLE

    doc, group = _layer_group_doc()
    panel.set_thumbnail_box(0)
    _show(panel, qapp, doc)
    try:
        assert row_labels(panel) == ["R3", "Shading", "R2", "R1", "R0"]
        assert [panel.list.item(i).data(_DEPTH_ROLE) for i in range(5)] == [0, 0, 1, 1, 0]
        assert panel._model_index_for(1) is None
        assert panel._model_index_for(2) == 2
        listing = panel.list
        option = listing.viewOptions()
        step = listing.style().pixelMetric(QStyle.PM_TreeViewIndentation)
        delegate = listing.itemDelegate()
        outer, member = (listing.model().index(row, 0) for row in (1, 2))
        assert delegate._indent(option, member) - delegate._indent(option, outer) == step
        assert not listing.item(1).icon().isNull() and listing.item(2).icon().isNull()
        assert doc.active_group is None
    finally:
        panel.hide()


def test_layer_group_disclosure_does_not_activate_and_range_skips_members(panel, qapp):
    doc, group = _layer_group_doc()
    panel.set_thumbnail_box(0)
    _show(panel, qapp, doc)
    activation = []
    panel.active_layer_changed.connect(lambda: activation.append(True))
    try:
        revision = doc.revision
        _group_click(panel, 1, disclosure=True)
        assert row_labels(panel) == ["R3", "Shading", "R0"]
        assert doc.collapsed_groups == {group}
        assert doc.active_index == 3 and doc.active_group is None and not activation
        assert not doc.history.undo_items() and doc.revision == revision
        _group_click(panel, 2, modifiers=Qt.ShiftModifier)
        assert panel.selected_nodes() == [
            ("layer", doc.layers[3].uid), ("group", group), ("layer", doc.layers[0].uid),
        ]
        assert panel.selected_indices() == [0, 3]
        _group_click(panel, 1)
        assert doc.active_group == group and doc.active_index == 2
        assert doc.collapsed_groups == {group}
        panel.select_layer(2)
        assert doc.active_group is None and not doc.collapsed_groups
        assert panel.list.currentItem().text() == "R2"
    finally:
        panel.hide()


@pytest.mark.parametrize("indexed", [False, True])
def test_layer_group_controls_edit_the_group_never_the_anchor(panel, indexed):
    doc, group = _layer_group_doc(indexed)
    panel.set_document(doc)
    panel.list.setCurrentRow(1)
    assert panel.selected_nodes() == [("group", group)] and not panel.selected_indices()
    assert panel.blend.itemText(0) == "Pass Through"
    assert panel.blend.count() > 1
    assert not panel.merge_button.isEnabled() and not panel.frame_delay.isEnabled()
    if indexed:
        assert not panel.opacity.isEnabled() and not panel.blend.isEnabled()
        assert panel.blend.toolTip().startswith("An indexed image does not blend:")
        return

    assert panel.opacity.toolTip() == "Layer group opacity"
    assert panel.blend.toolTip() == "Layer group blend mode"
    original = doc.layer_groups
    panel.opacity.setSliderDown(True)
    panel.opacity.setValue(75)
    panel.opacity.setValue(60)
    panel.opacity.setSliderDown(False)
    assert doc.layer_groups[0].opacity == 0.60 and doc.layers[2].opacity == 1.0
    assert [item.description for item in doc.history.undo_items()] == ["Layer Group Opacity"]
    doc.history.undo(doc)
    assert doc.layer_groups is original
    doc.history.redo(doc)
    assert doc.layer_groups[0].opacity == 0.60

    panel.list.setCurrentRow(2)
    assert panel.blend.itemText(0) == "Normal"
    panel.list.setCurrentRow(1)
    panel.blend.setCurrentIndex(panel.blend.findData(BlendMode.MULTIPLY))
    assert doc.layer_groups[0].blend_mode is BlendMode.MULTIPLY
    panel.blend.setCurrentIndex(0)
    assert doc.layer_groups[0].blend_mode is None
    assert doc.layers[2].blend_mode is BlendMode.NORMAL


def test_layer_group_checkbox_stays_in_sync_when_the_selected_parent_already_matches(panel, qapp):
    from PyQt5.QtTest import QTest

    doc, group = _layer_group_doc()
    child = doc.layers[2]
    commands.set_layer_field(doc, 2, "visible", False)
    doc.history.clear()
    doc.active_index = 2
    panel.set_thumbnail_box(0)
    _show(panel, qapp, doc)
    try:
        _group_click(panel, 1, modifiers=Qt.ControlModifier)
        assert panel.selected_nodes() == [("group", group), ("layer", child.uid)]
        row = _row_of(panel, 2)
        assert row.checkState() == Qt.Unchecked and doc.layer_groups[0].visible
        changes = []
        panel.list.itemChanged.connect(changes.append)

        QTest.mouseClick(panel.list.viewport(), Qt.LeftButton, pos=_checkbox_point(panel, 2))

        assert row in changes, "the click must reach the checkbox"
        assert doc.layer_groups[0].visible and not child.visible
        assert row.checkState() == Qt.Unchecked
        assert not doc.history.can_undo
        assert panel.selected_nodes() == [("group", group), ("layer", child.uid)]
    finally:
        panel.hide()


def test_layer_group_mixed_checkbox_lock_and_opacity_are_atomic(panel, qapp):
    from daubed.core.history import GroupItem

    doc, group = _layer_group_doc()
    panel.set_thumbnail_box(0)
    _show(panel, qapp, doc)
    try:
        _group_click(panel, 1, modifiers=Qt.ControlModifier)
        panel.set_document(doc)  # Same-document prune must retain the group.
        assert panel.selected_nodes() == [("layer", doc.layers[3].uid), ("group", group)]
        panel.list.item(1).setCheckState(Qt.Unchecked)
        assert isinstance(doc.history.undo_items()[-1], GroupItem)
        assert not doc.layer_groups[0].visible and not doc.layers[3].visible
        assert all(layer.visible for layer in doc.layers[:3])
        _click(panel, _slot(panel, 1).center())
        assert isinstance(doc.history.undo_items()[-1], GroupItem)
        assert doc.layer_groups[0].locked and doc.layers[3].locked
        assert not any(layer.locked for layer in doc.layers[:3])
        # The previously unchanged group joins the gesture on the second tick.
        commands.set_group_field(doc, group, "opacity", 0.8)
        panel.set_document(doc)
        before = len(doc.history.undo_items())
        original_groups = doc.layer_groups
        panel.opacity.setSliderDown(True)
        panel.opacity.setValue(80)
        panel.opacity.setValue(60)
        panel.opacity.setSliderDown(False)
        assert len(doc.history.undo_items()) == before + 1
        assert doc.layers[3].opacity == doc.layer_groups[0].opacity == 0.6
        doc.history.undo(doc)
        assert doc.layer_groups is original_groups and doc.layers[3].opacity == 1.0
        doc.history.redo(doc)
        assert doc.layers[3].opacity == doc.layer_groups[0].opacity == 0.6
    finally:
        panel.hide()
