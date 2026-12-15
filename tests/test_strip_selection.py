"""The strip's multi-selection in the window: what keeps or collapses it, and
running an operation or a macro over it."""

from __future__ import annotations

import numpy as np
import pytest
from PyQt5.QtCore import QEvent, Qt
from PyQt5.QtWidgets import QDialog

from daubed import macro_store
from daubed.core.document import Document
from daubed.core.geometry import Rect, Size
from daubed.core.history import commands
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.core.progress import Cancelled, RecordingProgress
from daubed.core.selection import Selection
from daubed.io import png_doc
from daubed.ops.macro import Macro, MacroStep
from daubed.ui import prompts
from daubed.ui.main_window import MACRO_SCOPE_SELECTED, STOP_RECORDING_FIRST
from daubed.ui.operation_dialog import OperationDialog
from tests.ops_fixtures import indexed_doc
from tests.test_document_strip import _centre_x, _drag, _send
from tests.test_main_window import persistent_window, settings  # noqa: F401 (fixtures)


def _rgba(shade: int) -> Document:
    pixels = np.zeros((4, 6, 4), dtype=np.uint8)
    pixels[:, :, 0] = np.arange(6, dtype=np.uint8) * 30 + shade
    pixels[:, :, 1] = shade
    pixels[:, :, 2] = 200
    pixels[:, :, 3] = 255
    return Document(size=Size(6, 4), kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels, name="L0")])


def _open(window, tmp_path, *stems, indexed=()):
    """Open one PNG per stem, in order; the last one ends up active."""
    entries = {}
    for i, stem in enumerate(stems):
        path = tmp_path / f"{stem}.png"
        png_doc.save(indexed_doc() if stem in indexed else _rgba(20 * i), path)
        assert window.load_path(path)
        entries[stem] = window._docset.active
    return entries


def _pixels(entry) -> bytes:
    return b"".join(layer.pixels.tobytes() for layer in entry.document.layers)


def _activate(window, entry) -> None:
    window.activate_document(window._docset.index_of(entry))


def _select(window, *entries) -> None:
    """Make `entries` the selection, the first one active, through the window."""
    _activate(window, entries[0])
    window._on_strip_select_requested([entry.uid for entry in entries], "range")


def _cell_point(window, entry):
    canvas = window.document_strip._content
    cell = next(c for c in canvas._cell_rects() if c.kind == "document" and c.entry is entry)
    return cell.box.center()


def _plain_click(window, entry) -> None:
    canvas = window.document_strip._content
    point = _cell_point(window, entry)
    _send(canvas, QEvent.MouseButtonPress, point)
    _send(canvas, QEvent.MouseButtonRelease, point)


def _history_shape(entry, since: int) -> list:
    """Each new undo item's type, label and provenance (presence, operation)."""
    shape = []
    for item in entry.document.history.undo_items()[since:]:
        tag = item.provenance
        shape.append((type(item), item.description, None if tag is None else tag.step.operation))
    return shape


@pytest.mark.parametrize("route, choice", [
    ("group", "outside"), ("group", "save"), ("group", "discard"), ("group", "no-prompt"),
    ("selected", "save"), ("selected", "discard"), ("selected", "no-prompt"),
])
def test_bulk_close_with_a_live_shape(
    persistent_window, tmp_path, qapp, discard_many_prompt, route, choice,
):
    from tests.test_main_window import _pending_shape

    window = persistent_window
    e = _open(window, tmp_path, "keep", "a", "b")
    window.document_groups.add("G", paths=[e["a"].path, e["b"].path])
    active = e["keep" if choice == "outside" else "b"]
    _activate(window, active)
    if route == "selected":
        _select(window, active, e["a"])
    before = _pixels(active)
    _pending_shape(window, qapp, style="outline")
    assert window.canvas.tool_is_live
    window.set_confirm_discard(choice != "no-prompt")
    if choice == "save":
        discard_many_prompt.answer = prompts.Decision.SAVE

    if route == "group":
        window.close_group("G")
    else:
        window.close_selected_images()

    assert list(window._docset) == [e["keep"]]
    assert discard_many_prompt.calls == int(choice in ("save", "discard"))
    assert window.canvas.tool_is_live == (choice == "outside")
    assert (_pixels(active) != before) == (choice in ("save", "no-prompt"))
    saved = png_doc.load(active.path)
    assert (saved.layers[0].pixels.tobytes() != before) == (choice == "save")


@pytest.mark.parametrize("choice", ["clean", "cancel", "discard", "save", "save-as-cancel"])
def test_close_selected_settles_once_before_removing_anything(
    window, tmp_path, monkeypatch, prompt, discard_many_prompt, choice,
):
    e = _open(window, tmp_path, "a", "keep", "b", "c")
    if choice == "save-as-cancel":
        window.new_file(Size(8, 8))
        e["c"] = window._docset.active
        monkeypatch.setattr("daubed.ui.main_window.ask_save_image_path", lambda *a, **k: ("", ""))
    if choice != "clean":
        for entry in (e["a"], e["c"]):
            _activate(window, entry)
            window._apply_operation("invert", {})
            assert window._entry_is_dirty(entry)
        discard_many_prompt.answer = {
            "cancel": prompts.Decision.CANCEL,
            "discard": prompts.Decision.DISCARD,
            "save": prompts.Decision.SAVE,
            "save-as-cancel": prompts.Decision.SAVE,
        }[choice]
    _select(window, e["a"], e["b"], e["c"])
    before = list(window._docset)
    action = window._actions["file-close-selected"]
    assert action.isEnabled() and action.text() == "Close 3 Selected &Images"

    action.trigger()

    assert prompt.calls == 0
    if choice == "clean":
        assert discard_many_prompt.calls == 0
    else:
        assert discard_many_prompt.subjects == ["selected"]
        expected = ["a.png", "Untitled" if choice == "save-as-cancel" else "c.png"]
        assert discard_many_prompt.name_lists == [expected]
    if choice in ("cancel", "save-as-cancel"):
        assert list(window._docset) == before
        assert window._docset.selection() == [e["a"], e["b"], e["c"]]
    else:
        assert list(window._docset) == [e["keep"]]
        assert window._docset.active is e["keep"]
        assert not action.isEnabled() and action.text() == "Close Selected &Images"
        assert window.status_message == "Closed 3 images"
    assert e["a"].document.history.is_clean == (choice in ("clean", "save", "save-as-cancel"))
    assert e["c"].document.history.is_clean == (choice in ("clean", "save"))


def test_close_selected_names_two_untitled_images_and_can_empty_the_window(
    window, discard_many_prompt,
):
    for _ in range(2):
        window.new_file(Size(8, 8))
        window._apply_operation("invert", {})
    _select(window, *window._docset)
    names = [window._docset.display_name(entry) for entry in window._docset]
    assert len(set(names)) == 2
    window.close_selected_images()
    assert discard_many_prompt.name_lists == [names]
    assert len(window._docset) == 0 and window.document is None
    assert not window._actions["file-close-selected"].isEnabled()


@pytest.mark.parametrize("tool", ["shapes", "move"])
def test_discarding_the_last_selected_images_clears_the_outgoing_tool(window, tmp_path, qapp, tool):
    from tests.test_main_window import _drag_on_canvas, _pending_shape

    e = _open(window, tmp_path, "a", "b")
    _select(window, e["b"], e["a"])
    if tool == "shapes":
        _pending_shape(window, qapp, style="outline")
    else:
        window._actions["edit-select-all"].trigger()
        window.select_tool("move")
        _drag_on_canvas(window, qapp, Qt.LeftButton, (1, 1), (2, 1))
    assert window.canvas.tool_is_live

    window.close_selected_images()

    assert window.document is None
    assert not window.canvas.tool_is_live
    next_entry = _open(window, tmp_path, "next")["next"]
    assert not window.canvas.tool_is_live
    assert window.canvas.floating_block is None and next_entry.document.history.is_clean


@pytest.mark.parametrize("target", ["same-file", "save-as"])
def test_close_selected_save_all_does_not_overwrite_another_target(
    window, tmp_path, monkeypatch, discard_many_prompt, save_refusal_prompt, target,
):
    first = _open(window, tmp_path, "a")["a"]
    if target == "same-file":
        assert window.load_path(first.path)
    else:
        window.new_file(Size(8, 8))
        monkeypatch.setattr("daubed.ui.main_window.ask_save_image_path",
                            lambda *a, **k: (str(first.path), ""))
    second = window._docset.active
    for entry in (first, second):
        _activate(window, entry)
        window._apply_operation("invert", {})
        assert window._entry_is_dirty(entry)
    _select(window, first, second)
    discard_many_prompt.answer = prompts.Decision.SAVE
    on_disk = png_doc.load(first.path).layers[0].pixels.tobytes()

    window.close_selected_images()

    assert list(window._docset) == [first, second]
    assert len(save_refusal_prompt.asked) == 1
    assert 'Another open image uses "a.png".' in save_refusal_prompt.asked[0][1]
    assert png_doc.load(first.path).layers[0].pixels.tobytes() == (
        on_disk if target == "same-file" else _pixels(first)
    )
    assert not second.document.history.is_clean


def test_close_selected_label_follows_collapse_and_close_stays_single(window, tmp_path):
    e = _open(window, tmp_path, "a", "b", "c", "d")
    window.document_groups.add("G", paths=[e["b"].path, e["c"].path])
    _select(window, *e.values())
    action = window._actions["file-close-selected"]
    assert action.text() == "Close 4 Selected &Images"
    window.toggle_group_collapsed("G")
    assert action.isEnabled() and action.text() == "Close 2 Selected &Images"
    window._actions["file-close"].trigger()
    assert list(window._docset) == [e["b"], e["c"], e["d"]]
    assert not action.isEnabled() and action.text() == "Close Selected &Images"


def test_close_selected_context_menu_only_for_members(window, tmp_path):
    e = _open(window, tmp_path, "a", "b", "c", "outside")

    def menu_for(stem):
        return window._build_document_menu(e[stem].uid)

    assert "Close 3 Selected Images" not in [a.text() for a in menu_for("outside").actions()]
    _select(window, e["a"], e["b"], e["c"])
    outside = menu_for("outside")
    assert [a.text() for a in outside.actions() if a.text().startswith("Close")] == [
        "Close Group", "Close",
    ]
    member = menu_for("b")
    assert [a.text() for a in member.actions()][-2:] == ["Close", "Close 3 Selected Images"]
    member.actions()[-1].trigger()
    assert list(window._docset) == [e["outside"]]


def test_close_selected_context_menu_keeps_the_targets_it_named(window, tmp_path):
    e = _open(window, tmp_path, "a", "b", "c")
    _select(window, e["a"], e["b"])
    context = window._build_document_menu(e["b"].uid)
    close = next(a for a in context.actions() if a.text() == "Close 2 Selected Images")
    _select(window, e["b"], e["c"])

    close.trigger()

    assert list(window._docset) == [e["c"]]


@pytest.mark.parametrize("route", ["window", "add-submenu"])
def test_new_group_moves_an_already_grouped_image(window, tmp_path, monkeypatch, route):
    path = _open(window, tmp_path, "a")["a"].path.resolve()
    window.document_groups.add("Old", paths=[path])
    monkeypatch.setattr(window, "_prompt_for_group_name", lambda *a: "New")
    if route == "window":
        window._actions["window-group-new"].trigger()
    else:
        window._rebuild_add_group_menu()
        window._add_group_menu.actions()[-1].trigger()
    assert window.document_groups["New"].paths == [path]
    assert window.document_groups["Old"].paths == []


def test_new_group_greyed_for_several_untitled_images_names_them_all(window):
    window.new_file(Size(8, 8))
    first = window._docset.active
    window.new_file(Size(8, 8))
    _select(window, first, window._docset.active)
    action = window._actions["window-group-new"]
    assert not action.isEnabled()
    assert action.statusTip() == "Save the selected images first: a group lists saved files."


def test_new_group_uses_selection_even_with_an_untitled_active_image(window, tmp_path, monkeypatch):
    e = _open(window, tmp_path, "a", "b", "outside")
    window.new_file(Size(8, 8))
    untitled = window._docset.active
    _select(window, untitled, e["a"], e["b"])
    action = window._actions["window-group-new"]
    assert action.isEnabled() and action.text() == "New &Group from 3 Selected Images..."
    monkeypatch.setattr(window, "_prompt_for_group_name", lambda *a: "Walk")
    window._new_group_command()
    assert window.document_groups["Walk"].paths == [e[stem].path.resolve() for stem in ("a", "b")]
    assert window.status_message == 'Created group "Walk" with 2 images; 1 untitled image skipped'
    assert window._docset.active is untitled
    assert window._actions["window-group-remove-image"].isEnabled()
    assert not window._actions["window-group-close"].isEnabled()
    window._collapse_image_selection()
    assert not action.isEnabled() and action.text() == "New &Group..."
    assert window._add_group_menu.title() == "&Add Image to Group"
    assert window._actions["window-group-remove-image"].text() == "&Remove Image from Group"


@pytest.mark.parametrize("route", ["window", "strip"])
def test_add_and_remove_group_act_on_the_selection_without_touching_outsiders(
    window, tmp_path, route
):
    e = _open(window, tmp_path, "a", "b", "c", "outside")
    window.document_groups.add("Old", paths=[e["a"].path])
    window.document_groups.add("Walk", paths=[e["b"].path, e["outside"].path])
    _select(window, e["a"], e["b"], e["c"])
    if route == "window":
        window._rebuild_add_group_menu()
        add = window._add_group_menu
        assert add.title() == "&Add 3 Selected Images to Group"
    else:
        context = window._build_document_menu(e["c"].uid)
        add = next(
            a.menu() for a in context.actions() if a.text() == "Add 3 Selected Images to Group"
        )
        outside = window._build_document_menu(e["outside"].uid)
        assert "Add Image to Group" in [a.text() for a in outside.actions()]
        assert "Remove Image from Group" in [a.text() for a in outside.actions()]
    walk = next(a for a in add.actions() if a.text() == "Walk")
    assert walk.isEnabled()  # b is already there, but a and c are not.
    walk.trigger()
    assert window.document_groups["Old"].paths == []
    assert set(window.document_groups["Walk"].paths) == {
        entry.path.resolve() for entry in e.values()
    }
    assert window._docset.active is e["a"]
    if route == "window":
        window._rebuild_add_group_menu()
        assert not next(a for a in add.actions() if a.text() == "Walk").isEnabled()
        remove = window._actions["window-group-remove-image"]
        assert remove.text() == "&Remove 3 Selected Images from Groups"
    else:
        context = window._build_document_menu(e["c"].uid)
        remove = next(
            a for a in context.actions() if a.text() == "Remove 3 Selected Images from Groups"
        )
    assert remove.isEnabled()
    remove.trigger()
    assert window.document_groups["Walk"].paths == [e["outside"].path.resolve()]
    assert not window._actions["window-group-remove-image"].isEnabled()


def test_convert_to_truecolour_targets_mixed_selection_and_skips_truecolour(
    window, tmp_path, selection_run_prompt,
):
    e = _open(window, tmp_path, "a", "active", "b", "outside", indexed=("a", "b", "outside"))
    _select(window, e["active"], e["a"], e["b"])
    action = window._actions["palette-to-rgba"]
    assert action.isEnabled()  # Only non-active members have work to do.
    selection_run_prompt.answer = "all"
    action.trigger()
    assert [e[key].document.kind for key in ("a", "active", "b", "outside")] == [
        PixelKind.RGBA8, PixelKind.RGBA8, PixelKind.RGBA8, PixelKind.INDEX8,
    ]
    assert [len(e[key].document.history.undo_items()) for key in e] == [1, 0, 1, 0]
    assert window.status_message == "Convert to Truecolour ran on 3 images: 2 changed"
    assert "active.png: ran, but changed nothing" in window.last_macro_summary
    assert not action.isEnabled()
    window.undo_across()
    assert all(e[key].document.kind is PixelKind.INDEX8 for key in ("a", "b"))


@pytest.mark.parametrize("problem", ["no-palette", "off-palette", "nonplain"])
def test_convert_selected_to_indexed_uses_remembered_palettes_without_dialogs(
    window, tmp_path, monkeypatch, selection_run_prompt, problem,
):
    indexed = ("a", "c", "b") if problem != "no-palette" else ("a", "c")
    e = _open(window, tmp_path, "a", "b", "c", indexed=indexed)
    indices = _pixels(e["a"])
    for key in ("a", "b"):
        entry = e[key]
        _activate(window, entry)
        if entry.document.palette is not None:
            window.convert_to_truecolour()
    if problem == "off-palette":
        window._apply_operation("invert", {})
    if problem == "nonplain":
        commands.set_layer_field(e["b"].document, 0, "opacity", 0.5)
    assert e["b"].document.kind is PixelKind.RGBA8
    _select(window, e["c"], e["a"], e["b"])
    action = window._actions["palette-to-indexed"]
    assert action.isEnabled()  # The active image is already indexed.
    selection_run_prompt.answer = "all"

    def unexpected(*args, **kwargs):
        pytest.fail("A batch conversion must not open a palette or refusal dialog")

    monkeypatch.setattr("daubed.ui.main_window.ConvertToIndexedDialog", unexpected)
    monkeypatch.setattr("PyQt5.QtWidgets.QMessageBox.information", unexpected)
    window.convert_to_indexed()
    assert e["a"].document.kind is PixelKind.INDEX8 and _pixels(e["a"]) == indices
    assert e["b"].document.kind is PixelKind.RGBA8
    assert len(e["c"].document.history.undo_items()) == 0
    assert "b.png:" in window.status_message
    assert {"no-palette": "no palette to return to", "off-palette": "exact",
            "nonplain": "opacity"}[problem] in window.status_message


@pytest.mark.parametrize("multi", [False, True])
def test_convert_to_indexed_one_target_still_opens_the_palette_dialog(
    window, tmp_path, monkeypatch, selection_run_prompt, multi,
):
    e = _open(window, tmp_path, "a", "b", indexed=("b",))
    _activate(window, e["a"])
    if multi:
        _select(window, e["a"], e["b"])
    selection_run_prompt.answer = "one"
    shown = []
    monkeypatch.setattr("daubed.ui.main_window.ConvertToIndexedDialog.exec_",
                        lambda dialog: shown.append(dialog) or QDialog.Rejected)
    window.convert_to_indexed()
    assert len(shown) == 1
    assert window._docset.selection() == [e["a"]]


def test_convert_selected_to_indexed_restores_each_palette_and_undoes_together(
    window, tmp_path, selection_run_prompt,
):
    outside = _open(window, tmp_path, "outside")["outside"]
    expected = []
    entries = []
    for i in (0, 1):
        path = tmp_path / f"palette-{i}.png"
        palette = Palette(np.array([[2, 3, 4, 255], [100 + i * 50, 20, 40, 255]], dtype=np.uint8))
        pixels = np.full((2, 2), i ^ 1, dtype=np.uint8)
        doc = Document(size=Size(2, 2), kind=PixelKind.INDEX8, palette=palette,
                       layers=[Layer(pixels=pixels, name="Background")])
        png_doc.save(doc, path)
        assert window.load_path(path)
        entry = window._docset.active
        entries.append(entry)
        expected.append((entry.document.palette, _pixels(entry)))
        window.convert_to_truecolour()
    _select(window, *entries)
    selection_run_prompt.answer = "all"

    window.convert_to_indexed()
    assert [(entry.document.palette, _pixels(entry)) for entry in entries] == expected
    window.undo_across()
    assert all(entry.document.kind is PixelKind.RGBA8 for entry in entries)
    window.redo_across()
    assert [(entry.document.palette, _pixels(entry)) for entry in entries] == expected
    assert outside.document.kind is PixelKind.RGBA8 and outside.document.history.is_clean


@pytest.mark.parametrize("indexed", [False, True])
def test_single_conversion_reports_already_in_that_mode(window, tmp_path, indexed):
    _open(window, tmp_path, "a", indexed=("a",) if indexed else ())
    if indexed:
        window.convert_to_indexed()
        assert window.status_message == "This image is already indexed."
    else:
        window.convert_to_truecolour()
        assert window.status_message == "This image is already truecolour."


# ----------------------------------------------------------------------
# What keeps or collapses the selection
# ----------------------------------------------------------------------


def test_modifier_requests_select_without_activating_and_say_how_many(window, tmp_path):
    e = _open(window, tmp_path, "a", "b", "c", "d")
    _activate(window, e["b"])
    window._on_strip_select_requested([e["d"].uid], "toggle")
    assert window._docset.active is e["b"]
    assert window._docset.selection() == [e["b"], e["d"]]
    assert window.status_message == "2 images selected"
    window._on_strip_select_requested([e["a"].uid, e["b"].uid], "range-add")
    assert window._docset.selection() == [e["a"], e["b"], e["d"]]
    assert window.status_message == "3 images selected"
    window._on_strip_select_requested([e["b"].uid, e["c"].uid], "range")
    assert window._docset.selection() == [e["b"], e["c"]]
    window._on_strip_select_requested([e["b"].uid], "toggle")
    assert window._docset.selection() == [e["b"], e["c"]], "the active image cannot leave"


@pytest.mark.parametrize("target", ["member", "active"])
def test_a_plain_click_collapses_a_multi_selection_onto_the_clicked_image(
    window, tmp_path, target,
):
    """Named control: routing the plain click straight to `activate_document`
    leaves the selection whole when the active thumbnail is clicked."""
    e = _open(window, tmp_path, "a", "b", "c")
    _select(window, e["a"], e["b"], e["c"])
    clicked = e["b"] if target == "member" else e["a"]
    _plain_click(window, clicked)
    assert window._docset.active is clicked
    assert window._docset.selection() == [clicked]
    assert window.document_strip._content._selected_uids == {clicked.uid}


def test_pressing_a_member_keeps_the_selection_until_release(window, tmp_path):
    e = _open(window, tmp_path, "a", "b", "c")
    _select(window, e["a"], e["b"])
    canvas = window.document_strip._content
    point = _cell_point(window, e["b"])
    _send(canvas, QEvent.MouseButtonPress, point)
    assert window._docset.active is e["b"]
    assert window._docset.selection() == [e["a"], e["b"]]
    _send(canvas, QEvent.MouseButtonRelease, point)
    assert window._docset.selection() == [e["b"]]


def test_dragging_a_selected_thumbnail_keeps_the_selection(window, tmp_path):
    """Named control: collapsing on press drops the selection on a drag."""
    e = _open(window, tmp_path, "a", "b", "c", "d")
    _select(window, e["d"], e["a"], e["b"])
    canvas = window.document_strip._content
    _drag(canvas, _centre_x(canvas, 1), canvas._movable_cells()[-1].box.right())
    assert list(window._docset) == [e["a"], e["c"], e["d"], e["b"]]
    assert window._docset.active is e["b"]
    assert window._docset.selection() == [e["a"], e["d"], e["b"]]


def test_pressing_an_unselected_thumbnail_collapses_onto_it(window, tmp_path):
    e = _open(window, tmp_path, "a", "b", "c")
    _select(window, e["a"], e["b"])
    canvas = window.document_strip._content
    _send(canvas, QEvent.MouseButtonPress, _cell_point(window, e["c"]))
    assert window._docset.selection() == [e["c"]]
    canvas._end_drag()


@pytest.mark.parametrize("onto_member", [False, True])
def test_ctrl_tab_keeps_the_selection_only_onto_a_member(window, tmp_path, onto_member):
    e = _open(window, tmp_path, "a", "b", "c")
    if onto_member:
        _select(window, e["a"], e["b"])
    else:
        _select(window, e["a"], e["c"])
    window._cycle_document(1)
    assert window._docset.active is e["b"]
    expected = [e["a"], e["b"]] if onto_member else [e["b"]]
    assert window._docset.selection() == expected
    # A later switch back onto a former member does not revive old extras.
    window._cycle_document(-1)
    assert window._docset.selection() == ([e["a"], e["b"]] if onto_member else [e["a"]])


def test_opening_a_file_collapses_the_selection_and_extras_stay_gone(window, tmp_path):
    e = _open(window, tmp_path, "a", "b")
    _select(window, e["a"], e["b"])
    opened = _open(window, tmp_path, "c")["c"]
    assert window._docset.selection() == [opened]
    _activate(window, e["a"])
    assert window._docset.selection() == [e["a"]]


@pytest.mark.parametrize("route", ["menu-save", "save-all"])
def test_saving_an_unselected_image_keeps_the_selection(window, tmp_path, route):
    """Named control: without the sandwich depth counter, the temporary
    activation of the unselected image collapses the selection."""
    e = _open(window, tmp_path, "a", "b", "c")
    window._apply_operation("invert", {})
    _select(window, e["a"], e["b"])
    assert not e["c"].document.history.is_clean
    if route == "menu-save":
        assert window._save_entry(e["c"].uid)
    else:
        window.save_all()
    assert e["c"].document.history.is_clean
    assert window._docset.active is e["a"]
    assert window._docset.selection() == [e["a"], e["b"]]
    assert window.document_strip._content._selected_uids == {e["a"].uid, e["b"].uid}


def test_closing_a_selected_image_drops_it_and_a_reopened_copy_is_not_selected(
    window, tmp_path,
):
    e = _open(window, tmp_path, "a", "b", "c")
    _select(window, e["a"], e["b"], e["c"])
    window.close_document(window._docset.index_of(e["b"]))
    assert window._docset.selection() == [e["a"], e["c"]]
    assert e["b"].uid not in window._docset._selected
    assert window.document_strip._content._selected_uids == {e["a"].uid, e["c"].uid}
    reopened = _open(window, tmp_path, "b")["b"]
    _activate(window, e["a"])
    assert reopened not in window._docset.selection()


def test_closing_active_images_in_turn_never_revives_a_stale_selection(
    window, tmp_path, selection_run_prompt,
):
    """Close C (A+B+C selected, C active), then close D: B slides in and must
    stand alone, not bring back A's ring and an "Apply to 2 images" question."""
    e = _open(window, tmp_path, "a", "b", "c", "d")
    _activate(window, e["c"])
    window._on_strip_select_requested([e["a"].uid], "toggle")
    window._on_strip_select_requested([e["b"].uid], "toggle")
    assert window._docset.selection() == [e["a"], e["b"], e["c"]]
    window.close_document(window._docset.index_of(e["c"]))
    assert window._docset.selection() == [e["d"]]
    window.close_document(window._docset.index_of(e["d"]))
    assert window._docset.active is e["b"]
    assert window._docset.selection() == [e["b"]]
    assert window.document_strip._content._selected_uids == {e["b"].uid}
    before = {stem: _pixels(e[stem]) for stem in ("a", "b")}
    window.run_operation("invert")
    assert selection_run_prompt.asked == []
    assert _pixels(e["a"]) == before["a"]
    assert _pixels(e["b"]) != before["b"]


@pytest.mark.parametrize("active_hidden", [False, True])
def test_collapsing_a_group_drops_its_members_from_the_selection(
    window, tmp_path, active_hidden,
):
    e = _open(window, tmp_path, "a", "b", "c", "d")
    window.document_groups.add("G", paths=[e["b"].path, e["c"].path])
    _select(window, e["b" if active_hidden else "a"], e["a"], e["b"], e["c"], e["d"])
    window.toggle_group_collapsed("G")
    active = window._docset.active
    assert active is (e["b"] if active_hidden else e["a"]), "a collapse never switches"
    if active_hidden:
        assert window._docset.selection() == [e["b"]]
    else:
        assert window._docset.selection() == [e["a"], e["d"]]


def test_a_run_after_collapsing_a_selected_range_touches_no_hidden_member(
    window, tmp_path, selection_run_prompt,
):
    """Named control: without the collapse prune, the hidden members run too."""
    e = _open(window, tmp_path, "a", "b", "c", "d")
    window.document_groups.add("G", paths=[e["b"].path, e["c"].path])
    _activate(window, e["a"])
    window._on_strip_select_requested([entry.uid for entry in e.values()], "range")
    window.toggle_group_collapsed("G")
    before = {stem: _pixels(entry) for stem, entry in e.items()}
    selection_run_prompt.answer = "all"
    window.run_operation("invert")
    assert selection_run_prompt.asked == [("Invert Colours", 2)]
    changed = {stem for stem, entry in e.items() if _pixels(entry) != before[stem]}
    assert changed == {"a", "d"}


def test_every_strip_refresh_hands_over_the_selection(window, tmp_path):
    """An edit's deferred refresh, an activation and a close each repaint the
    strip; none may drop the ring by forgetting the selected uids."""
    e = _open(window, tmp_path, "a", "b", "c", "d")
    _select(window, e["a"], e["b"], e["c"])
    canvas = window.document_strip._content
    expected = {e["a"].uid, e["b"].uid, e["c"].uid}
    window._apply_operation("invert", {})
    assert canvas._selected_uids == expected
    _activate(window, e["c"])
    assert canvas._selected_uids == expected
    window.close_document(window._docset.index_of(e["d"]))
    assert canvas._selected_uids == expected


# ----------------------------------------------------------------------
# Running an operation over the selection
# ----------------------------------------------------------------------


@pytest.fixture
def accepted_dialogs(monkeypatch):
    """Accept every generated operation dialog, remembering its title."""
    titles = []

    def accept(self):
        titles.append(self.windowTitle())
        return QDialog.Accepted

    monkeypatch.setattr(OperationDialog, "exec_", accept)
    return titles


def test_a_selection_of_one_runs_as_before_without_asking(
    window, tmp_path, selection_run_prompt, accepted_dialogs,
):
    e = _open(window, tmp_path, "a", "b")
    before = {stem: _pixels(entry) for stem, entry in e.items()}
    window.run_operation("blur")
    assert selection_run_prompt.asked == []
    assert accepted_dialogs == ["Blur..."]
    changed = {stem for stem, entry in e.items() if _pixels(entry) != before[stem]}
    assert changed == {"b"}


def test_cancel_at_the_question_runs_nothing_and_opens_no_dialog(
    window, tmp_path, selection_run_prompt, accepted_dialogs,
):
    e = _open(window, tmp_path, "a", "b", "c")
    _select(window, e["a"], e["b"], e["c"])
    items = {stem: entry.document.history.undo_items() for stem, entry in e.items()}
    selection_run_prompt.answer = None
    window.run_operation("blur")
    assert selection_run_prompt.asked == [("Blur", 3)]
    assert accepted_dialogs == []
    for stem, entry in e.items():
        assert entry.document.history.undo_items() == items[stem]
    assert window._docset.selection() == [e["a"], e["b"], e["c"]]


def test_this_image_only_runs_on_the_active_image_and_collapses_the_selection(
    window, tmp_path, selection_run_prompt, accepted_dialogs,
):
    e = _open(window, tmp_path, "a", "b", "c")
    _select(window, e["b"], e["a"], e["c"])
    before = {stem: _pixels(entry) for stem, entry in e.items()}
    selection_run_prompt.answer = "one"
    window.run_operation("blur")
    assert accepted_dialogs == ["Blur..."]
    changed = {stem for stem, entry in e.items() if _pixels(entry) != before[stem]}
    assert changed == {"b"}
    assert window._docset.selection() == [e["b"]]


def test_a_run_on_the_selection_leaves_each_image_what_a_single_run_leaves(
    window, tmp_path, selection_run_prompt, accepted_dialogs,
):
    """Named control: folding the selection run wraps each image's item in a
    group with no provenance of its own, so neither label nor tag matches."""
    e = _open(window, tmp_path, "a", "b", "single")
    since = {stem: len(entry.document.history.undo_items()) for stem, entry in e.items()}
    window.run_operation("blur")
    single = _history_shape(e["single"], since["single"])
    assert single and all(operation == "blur" for _type, _label, operation in single)
    _select(window, e["a"], e["b"])
    selection_run_prompt.answer = "all"
    window.run_operation("blur")
    assert accepted_dialogs == ["Blur...", "Blur (2 selected images)"]
    for stem in ("a", "b"):
        assert _history_shape(e[stem], since[stem]) == single
    assert window._docset.active is e["a"]


def test_one_dialog_one_set_of_values_and_a_refusal_named_in_the_summary(
    window, tmp_path, selection_run_prompt, monkeypatch,
):
    e = _open(window, tmp_path, "a", "pal", "c", indexed=("pal",))
    _select(window, e["a"], e["pal"], e["c"])
    pal_items = e["pal"].document.history.undo_items()
    pal_pixels = _pixels(e["pal"])
    opened = []

    def accept(self):
        opened.append(self.windowTitle())
        self._set_value("radius", 3)
        return QDialog.Accepted

    monkeypatch.setattr(OperationDialog, "exec_", accept)
    selection_run_prompt.answer = "all"
    window.start_macro_recording()
    try:
        window.run_operation("blur")
    finally:
        recorded = window.macro_recorder.stop()
    assert opened == ["Blur (3 selected images)"]
    for stem in ("a", "c"):
        [tag] = {item.provenance for item in e[stem].document.history.undo_items()[-1:]}
        assert tag.step.operation == "blur" and tag.step.values["radius"] == 3
    assert e["pal"].document.history.undo_items() == pal_items
    assert _pixels(e["pal"]) == pal_pixels
    assert window.status_message.startswith("Blur ran on 3 images")
    assert window.status_message.endswith("2 changed, 1 refused")
    assert any(line.startswith("pal.png: ") for line in window.last_macro_summary)
    assert [step.operation for step in recorded] == ["blur"]
    assert recorded[0].values["radius"] == 3


def test_the_active_image_refusing_the_values_runs_nothing(
    window, tmp_path, selection_run_prompt, monkeypatch,
):
    e = _open(window, tmp_path, "a", "b")
    _select(window, e["a"], e["b"])
    items = {stem: entry.document.history.undo_items() for stem, entry in e.items()}
    monkeypatch.setattr(OperationDialog, "exec_", lambda self: QDialog.Accepted)
    from daubed.ops.base import Availability

    monkeypatch.setattr(
        type(window._operation("blur")), "can_run",
        lambda self, document, values=None: Availability(False, "Not with these values."),
    )
    selection_run_prompt.answer = "all"
    window.run_operation("blur")
    assert window.status_message == "Not with these values."
    for stem, entry in e.items():
        assert entry.document.history.undo_items() == items[stem]


def test_a_cancel_partway_keeps_the_finished_images_and_says_so(
    window, tmp_path, selection_run_prompt, accepted_dialogs, progress_dialog,
):
    from tests.test_macro import _damaged_rgba

    entries = []
    for stem in ("a", "b", "c"):
        path = tmp_path / f"{stem}.png"
        png_doc.save(_damaged_rgba(), path)
        window.load_path(path)
        entry = window._docset.active
        entry.document.selection = Selection.from_rect(Rect(8, 8, 6, 6))
        entries.append(entry)
    a, b, c = entries
    _select(window, a, b, c)
    since = {entry.uid: len(entry.document.history.undo_items()) for entry in entries}

    class CancelOnB(RecordingProgress):
        def report(self, done, total, note=""):
            super().report(done, total, note)
            if window._docset.active is b:
                raise Cancelled

    progress_dialog.progress = CancelOnB()
    selection_run_prompt.answer = "all"
    window.run_operation("smart_fill")
    assert [title for _parent, title in progress_dialog.opened] == ["Smart Fill..."] * 2
    assert len(a.document.history.undo_items()) > since[a.uid]
    assert len(b.document.history.undo_items()) == since[b.uid]
    assert len(c.document.history.undo_items()) == since[c.uid]
    assert "cancelled" in window.status_message
    assert window._docset.active is a


def test_a_second_operation_fired_mid_run_is_ignored(
    window, tmp_path, selection_run_prompt, monkeypatch,
):
    e = _open(window, tmp_path, "a", "b", "c")
    _select(window, e["a"], e["b"], e["c"])
    original = window._replay_on_active
    nested = []
    finished = []
    window.operation_finished.connect(lambda: finished.append(True))

    def replay_and_interrupt(*args, **kwargs):
        before = len(window._document.history.undo_items())
        window.run_operation("invert")
        nested.append(
            (window._operation_running, len(window._document.history.undo_items()) - before)
        )
        return original(*args, **kwargs)

    monkeypatch.setattr(window, "_replay_on_active", replay_and_interrupt)
    selection_run_prompt.answer = "all"
    window.run_operation("invert")
    assert selection_run_prompt.asked == [("Invert Colours", 3)]
    assert nested == [(True, 0)] * 3
    assert finished == [True]
    assert not window._operation_running


# ----------------------------------------------------------------------
# Macros over the selection
# ----------------------------------------------------------------------


def _save_macro(macro_dir, window):
    macro_store.save(Macro("flip", "Flip", (MacroStep("invert", {}),)), macro_dir)
    window.reload_macros()
    return window._macro_row_actions["flip"]


@pytest.mark.parametrize(
    "answer, expected", [(None, set()), ("one", {"b"}), ("all", {"a", "b", "c"})]
)
def test_a_macro_row_asks_with_a_multi_selection_and_follows_the_answer(
    window,
    tmp_path,
    macro_dir,
    selection_run_prompt,
    answer,
    expected,
):
    e = _open(window, tmp_path, "a", "b", "c", "d")
    row = _save_macro(macro_dir, window)
    _select(window, e["b"], e["a"], e["c"])
    assert row.statusTip() == "Run this macro on the 3 selected images (1 step)."
    before = {stem: _pixels(entry) for stem, entry in e.items()}
    selection_run_prompt.answer = answer
    row.trigger()
    assert selection_run_prompt.asked == [("Flip", 3)]
    changed = {stem for stem, entry in e.items() if _pixels(entry) != before[stem]}
    assert changed == expected
    assert window._docset.active is e["b"]
    kept = [e["b"]] if answer == "one" else [e["a"], e["b"], e["c"]]
    assert window._docset.selection() == kept
    if answer == "all":
        for stem in expected:
            assert e[stem].document.history.undo_items()[-1].description == 'Macro "Flip"'


def test_a_macro_row_does_not_ask_for_a_selection_of_one(
    window, tmp_path, macro_dir, selection_run_prompt,
):
    e = _open(window, tmp_path, "a", "b")
    row = _save_macro(macro_dir, window)
    assert row.statusTip() == "Run this macro on the current image (1 step)."
    before = {stem: _pixels(entry) for stem, entry in e.items()}
    row.trigger()
    assert selection_run_prompt.asked == []
    changed = {stem for stem, entry in e.items() if _pixels(entry) != before[stem]}
    assert changed == {"b"}


def test_a_macro_row_while_recording_refuses_before_asking(
    window, tmp_path, macro_dir, selection_run_prompt,
):
    e = _open(window, tmp_path, "a", "b")
    _save_macro(macro_dir, window)
    _select(window, e["a"], e["b"])
    window.start_macro_recording()
    try:
        assert window._run_macro_row("flip") is None
    finally:
        window.macro_recorder.stop()
    assert selection_run_prompt.asked == []
    assert window.status_message == STOP_RECORDING_FIRST


def test_the_selected_scope_runs_a_macro_on_the_selection(window, tmp_path, macro_dir):
    e = _open(window, tmp_path, "a", "b", "c")
    _save_macro(macro_dir, window)
    _select(window, e["c"], e["a"])
    before = {stem: _pixels(entry) for stem, entry in e.items()}
    results = window.run_macro("flip", MACRO_SCOPE_SELECTED)
    assert [entry for entry, _outcome in results] == [e["a"], e["c"]]
    changed = {stem for stem, entry in e.items() if _pixels(entry) != before[stem]}
    assert changed == {"a", "c"}


def test_the_selected_scope_transfers_to_the_selection_but_never_the_source(
    window, tmp_path,
):
    e = _open(window, tmp_path, "src", "b", "c", "d")
    _activate(window, e["src"])
    window._apply_operation("invert", {})
    _select(window, e["src"], e["b"], e["d"])
    before = {stem: _pixels(entry) for stem, entry in e.items()}
    results = window.transfer_steps(
        (MacroStep("invert", {}),), MACRO_SCOPE_SELECTED, None, source=e["src"]
    )
    assert [entry for entry, _outcome in results] == [e["b"], e["d"]]
    changed = {stem for stem, entry in e.items() if _pixels(entry) != before[stem]}
    assert changed == {"b", "d"}


def test_selection_status_tip_follows_a_collapse_back_to_one(window, tmp_path, macro_dir):
    e = _open(window, tmp_path, "a", "b")
    row = _save_macro(macro_dir, window)
    _select(window, e["a"], e["b"])
    assert row.statusTip() == "Run this macro on the 2 selected images (1 step)."
    _plain_click(window, e["a"])
    assert row.statusTip() == "Run this macro on the current image (1 step)."


def test_modifier_presses_on_the_window_strip_reach_the_selection(window, tmp_path):
    """The strip's request signal is wired to the window, not just emitted."""
    e = _open(window, tmp_path, "a", "b", "c")
    _activate(window, e["a"])
    canvas = window.document_strip._content
    _send(canvas, QEvent.MouseButtonPress, _cell_point(window, e["c"]), modifiers=Qt.ShiftModifier)
    _send(canvas, QEvent.MouseButtonRelease, _cell_point(window, e["c"]))
    assert window._docset.active is e["a"]
    assert window._docset.selection() == [e["a"], e["b"], e["c"]]
    _send(
        canvas, QEvent.MouseButtonPress, _cell_point(window, e["b"]), modifiers=Qt.ControlModifier
    )
    _send(canvas, QEvent.MouseButtonRelease, _cell_point(window, e["b"]))
    assert window._docset.selection() == [e["a"], e["c"]]


# ----------------------------------------------------------------------
# Ways back to one image
# ----------------------------------------------------------------------


def _wizard_inverts(monkeypatch) -> None:
    from daubed.ui.recolour_wizard_dialog import RecolourWizardDialog

    def exec_(self):
        self.add_step("invert")
        return QDialog.Accepted

    monkeypatch.setattr(RecolourWizardDialog, "exec_", exec_)


#: Every route to the "Apply X to N selected images?" question.
PROMPT_SITES = {
    "operation": lambda window: window.run_operation("invert"),
    "macro row": lambda window: window._macro_row_actions["flip"].trigger(),
    "recolour wizard": lambda window: window.open_recolour_wizard(),
    "geometry": lambda window: window.rotate_180(),
}


# Control: reverted by not collapsing on "one" in `_ask_selection_run`, every
# "one" case goes red; calling `prompts.ask_selection_run` directly at one
# site again reddens that site's case alone.
@pytest.mark.parametrize("answer", [None, "one"])
@pytest.mark.parametrize("site", list(PROMPT_SITES))
def test_this_image_only_collapses_the_selection_at_every_site_and_cancel_keeps_it(
    window, tmp_path, macro_dir, monkeypatch, selection_run_prompt, accepted_dialogs,
    site, answer,
):
    e = _open(window, tmp_path, "a", "b", "c")
    _save_macro(macro_dir, window)
    _wizard_inverts(monkeypatch)
    _select(window, e["b"], e["a"], e["c"])
    before = {stem: _pixels(entry) for stem, entry in e.items()}
    selection_run_prompt.answer = answer
    PROMPT_SITES[site](window)
    assert [count for _title, count in selection_run_prompt.asked] == [3]
    changed = {stem for stem, entry in e.items() if _pixels(entry) != before[stem]}
    kept = [e["b"]] if answer == "one" else [e["a"], e["b"], e["c"]]
    assert changed == (set() if answer is None else {"b"})
    assert window._docset.active is e["b"]
    assert window._docset.selection() == kept
    assert window.document_strip._content._selected_uids == {entry.uid for entry in kept}


def test_this_image_only_then_cancelling_the_dialog_stays_collapsed(
    window, tmp_path, selection_run_prompt, monkeypatch,
):
    """The answer said which image; the dialog's Cancel is about the values."""
    e = _open(window, tmp_path, "a", "b", "c")
    _select(window, e["b"], e["a"], e["c"])
    monkeypatch.setattr(OperationDialog, "exec_", lambda self: QDialog.Rejected)
    selection_run_prompt.answer = "one"
    window.run_operation("blur")
    assert window._docset.selection() == [e["b"]]


def _escape_on_canvas(window) -> None:
    from PyQt5.QtTest import QTest

    QTest.keyClick(window.canvas, Qt.Key_Escape)


# Control: reverted by connecting `deselect_requested` back to `deselect`,
# this goes red.
def test_escape_on_the_canvas_with_no_pixel_selection_collapses_and_records_nothing(
    window, tmp_path,
):
    e = _open(window, tmp_path, "a", "b", "c")
    _select(window, e["b"], e["a"], e["c"])
    items = {stem: len(entry.document.history.undo_items()) for stem, entry in e.items()}
    _escape_on_canvas(window)
    assert window._docset.selection() == [e["b"]]
    assert window.document_strip._content._selected_uids == {e["b"].uid}
    assert {stem: len(entry.document.history.undo_items()) for stem, entry in e.items()} == items
    assert window.status_message == "1 image selected"


# Control: reverted by trying the collapse before the pixel deselect, this
# goes red.
def test_escape_on_the_canvas_drops_a_pixel_selection_first_and_the_images_second(
    window, tmp_path,
):
    e = _open(window, tmp_path, "a", "b", "c")
    _select(window, e["b"], e["a"], e["c"])
    document = e["b"].document
    document.selection = Selection.from_rect(Rect(0, 0, 2, 2))
    items = len(document.history.undo_items())
    _escape_on_canvas(window)
    assert document.selection is None
    assert document.history.undo_items()[-1].description == "Deselect"
    assert window._docset.selection() == [e["a"], e["b"], e["c"]]
    items = len(document.history.undo_items())
    _escape_on_canvas(window)
    assert window._docset.selection() == [e["b"]]
    assert len(document.history.undo_items()) == items


def test_escape_mid_stroke_cancels_the_stroke_and_keeps_both_selections(window, tmp_path):
    e = _open(window, tmp_path, "a", "b", "c")
    _select(window, e["b"], e["a"], e["c"])
    document = e["b"].document
    document.selection = Selection.from_rect(Rect(0, 0, 2, 2))
    window.canvas._stroking = True
    _escape_on_canvas(window)
    assert window.canvas._stroking is False
    assert document.selection is not None
    assert window._docset.selection() == [e["a"], e["b"], e["c"]]


def _shown(window, qapp) -> None:
    from PyQt5.QtTest import QTest
    from PyQt5.QtWidgets import QApplication

    window.show()
    QApplication.setActiveWindow(window)
    QTest.qWaitForWindowExposed(window)
    window.canvas.setFocus(Qt.OtherFocusReason)
    qapp.processEvents()


# Control: reverted by dropping the strip-focus branch from
# `MainWindow.keyPressEvent`, this goes red.
def test_ctrl_clicking_thumbnails_then_escape_collapses_the_selection(window, qapp, tmp_path):
    """Real clicks, not `_send`: the non-spontaneous press skips the focus
    hand-off that puts the keyboard in the strip's scroll area, which is the
    whole case. The scroll area declines Escape, so it reaches the window."""
    from PyQt5.QtTest import QTest
    from PyQt5.QtWidgets import QApplication

    e = _open(window, tmp_path, "a", "b", "c")
    _shown(window, qapp)
    canvas = window.document_strip._content
    for stem in ("a", "b"):
        QTest.mouseClick(canvas, Qt.LeftButton, Qt.ControlModifier, _cell_point(window, e[stem]))
    assert window._docset.selection() == [e["a"], e["b"], e["c"]]
    focus = QApplication.focusWidget()
    assert focus is not None and window.document_strip.isAncestorOf(focus)
    QTest.keyClick(focus, Qt.Key_Escape)
    assert window._docset.active is e["c"]
    assert window._docset.selection() == [e["c"]]
    assert window.status_message == "1 image selected"


# Control: reverted by collapsing on any declined Escape in
# `MainWindow.keyPressEvent`, whatever has focus, this goes red.
def test_escape_declined_by_a_spin_box_keeps_the_image_selection(window, qapp, tmp_path):
    from PyQt5.QtTest import QTest

    e = _open(window, tmp_path, "a", "b", "c")
    _shown(window, qapp)
    _select(window, e["b"], e["a"], e["c"])
    window.select_tool("brush")
    size = window.options_strip.fields["size"]
    size.setFocus(Qt.TabFocusReason)
    qapp.processEvents()
    QTest.keyClick(size, Qt.Key_Escape)
    assert window._docset.selection() == [e["a"], e["b"], e["c"]]


def test_escape_from_the_strip_cancels_a_live_tool_first_then_collapses(
    window, qapp, tmp_path,
):
    """One thing per press, as on the canvas."""
    from PyQt5.QtTest import QTest

    from tests.test_main_window import _pending_shape

    e = _open(window, tmp_path, "a", "b", "c")
    _shown(window, qapp)
    _pending_shape(window, qapp, style="outline")
    _select(window, e["c"], e["a"], e["b"])
    scroll = window.document_strip._scroll
    scroll.setFocus(Qt.MouseFocusReason)
    qapp.processEvents()
    assert window.canvas.tool_is_live is True
    QTest.keyClick(scroll, Qt.Key_Escape)
    assert window.canvas.tool_is_live is False
    assert window._docset.selection() == [e["a"], e["b"], e["c"]]
    QTest.keyClick(scroll, Qt.Key_Escape)
    assert window._docset.selection() == [e["c"]]


def test_escape_mid_drag_in_the_strip_cancels_only_the_drag(window, qapp, tmp_path):
    from PyQt5.QtCore import QPoint
    from PyQt5.QtTest import QTest

    e = _open(window, tmp_path, "a", "b", "c")
    _select(window, e["c"], e["a"], e["b"])
    canvas = window.document_strip._content
    start = _cell_point(window, e["c"])
    _send(canvas, QEvent.MouseButtonPress, start)
    _send(canvas, QEvent.MouseMove, QPoint(_centre_x(canvas, 0), start.y()))
    assert canvas._dragging is True
    QTest.keyClick(canvas, Qt.Key_Escape)
    assert canvas._dragging is False
    assert window._docset.selection() == [e["a"], e["b"], e["c"]]
    _send(canvas, QEvent.MouseButtonRelease, QPoint(_centre_x(canvas, 0), start.y()))
    assert list(window._docset) == [e["a"], e["b"], e["c"]]


def test_deselect_other_images_is_live_only_with_several_selected(window, tmp_path):
    from daubed.ui import command_registry

    action = window._actions["window-deselect-images"]
    assert command_registry.by_id()["window-deselect-images"].default == ""
    assert window._window_menu.actions()[-1] is action
    assert window._window_menu.actions()[-2].isSeparator()
    assert not action.isEnabled()
    e = _open(window, tmp_path, "a", "b", "c")
    assert not action.isEnabled()
    _select(window, e["b"], e["a"], e["c"])
    assert action.isEnabled()
    items = len(e["b"].document.history.undo_items())
    action.trigger()
    assert window._docset.selection() == [e["b"]]
    assert window.document_strip._content._selected_uids == {e["b"].uid}
    assert len(e["b"].document.history.undo_items()) == items
    assert not action.isEnabled()
    # An activation onto a non-member shrinks the visible selection too.
    _select(window, e["a"], e["b"])
    assert action.isEnabled()
    _activate(window, e["c"])
    assert not action.isEnabled()


@pytest.mark.parametrize("target", ["member", "active"])
def test_a_plain_click_out_of_a_multi_selection_says_one_image_selected(
    window, tmp_path, target,
):
    e = _open(window, tmp_path, "a", "b", "c")
    _select(window, e["a"], e["b"], e["c"])
    _plain_click(window, e["b"] if target == "member" else e["a"])
    assert window.status_message == "1 image selected"


# Control: reverted by showing "1 image selected" on every
# `_selection_changed`, this goes red.
def test_a_plain_click_with_one_selected_says_nothing(window, tmp_path):
    e = _open(window, tmp_path, "a", "b")
    window._show_status_message("unchanged", 5000)
    _plain_click(window, e["b"])
    assert window.status_message == "unchanged"
