"""SVG import through the window: the size prompt on every prompting open,
a cancel that is neither an open nor a failure, the opens that never prompt,
and the size dialog itself.

`conftest.py`'s autouse `svg_size_prompt` stands in for the dialog and
answers Cancel unless a test sets `.answer`.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from PyQt5.QtWidgets import QFileDialog, QMessageBox

from daubed.core.document import blank_document
from daubed.core.geometry import Size
from daubed.io import png_doc, svg_doc
from daubed.io.svg_doc import SvgSize
from daubed.ui import geometry_dialog
from daubed.ui.addon_host import AddonHost, ScriptOpener
from daubed.ui.svg_size_dialog import SvgSizeDialog, drawn_note

NS = 'xmlns="http://www.w3.org/2000/svg"'


def _svg(tmp_path, name="drawing.svg", width=30, height=10) -> Path:
    path = tmp_path / name
    path.write_text(
        f'<svg {NS} width="{width}" height="{height}">'
        '<rect width="100%" height="100%" fill="red"/></svg>'
    )
    return path


@pytest.fixture
def sample_png(tmp_path) -> Path:
    path = tmp_path / "sample.png"
    png_doc.save(blank_document(Size(4, 4), white_background=True), path)
    return path


@pytest.fixture
def criticals(monkeypatch):
    """Every `QMessageBox.critical`, recorded rather than shown."""
    shown = []
    monkeypatch.setattr(
        QMessageBox, "critical", staticmethod(lambda *args: shown.append(args))
    )
    return shown


@pytest.fixture
def never_asked(svg_size_prompt, monkeypatch):
    """Replaces the autouse recorder with one that fails the test if the size
    prompt is shown at all. Depends on it so it is installed after it."""
    from daubed.ui import svg_size_dialog

    def refuse(*_args):
        raise AssertionError("the SVG size prompt was shown")

    monkeypatch.setattr(svg_size_dialog, "ask_svg_size", refuse)


def test_the_size_cap_is_the_resize_dialogs_largest_edge():
    assert svg_doc.MAX_SIDE == geometry_dialog.MAX_DIMENSION


# ----------------------------------------------------------------------
# Prompting opens
# ----------------------------------------------------------------------
def test_an_accepted_prompt_opens_at_the_chosen_size(window, tmp_path, svg_size_prompt):
    path = _svg(tmp_path)
    svg_size_prompt.answer = SvgSize(width=60)

    assert window.load_path(path) is True

    assert window.document.size == Size(60, 20)
    [(asked_path, info)] = svg_size_prompt.asked
    assert asked_path == path
    assert info.fitted == Size(30, 10)


def test_a_cancelled_prompt_opens_nothing_and_reports_nothing(
    window, tmp_path, svg_size_prompt, criticals
):
    """Revert: drop the `options is None` return in `_open_path`, and the
    cancelled open loads at the declared size instead."""
    before = len(window._docset)
    assert window.load_path(_svg(tmp_path)) is False
    assert len(window._docset) == before
    assert criticals == []
    assert len(svg_size_prompt.asked) == 1


def test_a_cancel_is_counted_as_skipped_not_failed(window, tmp_path, sample_png):
    drawing = _svg(tmp_path)
    opened, failed, skipped = window._load_each(
        [drawing, sample_png], report_errors=False
    )
    assert (opened, failed, skipped) == (1, [], [drawing])


def test_a_group_with_a_cancelled_svg_reports_no_failure(window, tmp_path, sample_png):
    drawing = _svg(tmp_path)
    window.document_groups.add("Mixed", paths=[drawing, sample_png])

    window.open_group("Mixed")

    assert len(window._docset) == 1
    assert "could not open" not in window.status_message
    assert window.status_message == 'Opened 1 of 2 in "Mixed"'


def test_a_drop_with_a_cancelled_svg_names_nothing_as_failed(
    window, tmp_path, sample_png
):
    window._handle_dropped_files([_svg(tmp_path), sample_png])

    assert len(window._docset) == 1
    assert window.status_message == "Opened 1 of 2 dropped files"


def test_a_missing_svg_gets_the_ordinary_failure_report(
    window, tmp_path, criticals, never_asked
):
    """`_load_options_for` must never raise: a missing Open Recent entry or
    an unmounted group member reaches the load's own failure report."""
    missing = tmp_path / "gone.svg"

    window._open_recent_command(missing)
    assert len(criticals) == 1

    window.document_groups.add("Gone", paths=[missing])
    window.open_group("Gone")
    assert "could not open: gone.svg" in window.status_message


def test_import_as_layers_asks_and_a_cancel_imports_nothing(
    window, tmp_path, sample_png, svg_size_prompt, criticals, monkeypatch
):
    window.load_path(sample_png)
    layers = len(window.document.layers)

    window._import_paths([_svg(tmp_path)])
    assert len(window.document.layers) == layers
    assert criticals == []

    svg_size_prompt.answer = SvgSize(width=30)
    sources = []
    monkeypatch.setattr(
        window, "_import_sources", lambda batch, *_a, **_k: sources.extend(batch)
    )
    window._import_paths([_svg(tmp_path)])
    assert [source.size for source in sources] == [Size(30, 10)]
    assert sources[0].layers[0].name == "drawing"


def test_import_sprite_sheet_asks_and_a_cancel_stops_quietly(
    window, tmp_path, sample_png, svg_size_prompt, criticals, monkeypatch
):
    window.load_path(sample_png)
    drawing = _svg(tmp_path)
    monkeypatch.setattr(
        QFileDialog, "getOpenFileName", staticmethod(lambda *a, **k: (str(drawing), ""))
    )
    sliced = []
    monkeypatch.setattr(
        window, "_slice_with_dialog", lambda source, *_: sliced.append(source)
    )

    window.import_sprite_sheet()
    assert sliced == [] and criticals == []

    svg_size_prompt.answer = SvgSize(height=40)
    window.import_sprite_sheet()
    assert [source.size for source in sliced] == [Size(120, 40)]


# ----------------------------------------------------------------------
# Opens that never prompt
# ----------------------------------------------------------------------
def test_an_addon_open_uses_the_declared_size_without_asking(
    window, tmp_path, never_asked
):
    assert AddonHost(window, "test").open_path(_svg(tmp_path)) is True
    assert window.document.size == Size(30, 10)


def test_a_script_open_uses_the_declared_size_without_asking(
    window, tmp_path, never_asked
):
    document = ScriptOpener(window, "test").open_path(_svg(tmp_path, width=12, height=8))
    assert document is not None and document.size == Size(12, 8)


def test_ctrl_s_on_an_opened_svg_opens_save_as(
    window, tmp_path, svg_size_prompt, monkeypatch
):
    svg_size_prompt.answer = SvgSize(width=30)
    assert window.load_path(_svg(tmp_path)) is True
    calls = []
    monkeypatch.setattr(window, "save_file_as", lambda: calls.append(True) or True)

    assert window.save_file() is True
    assert calls == [True]


# ----------------------------------------------------------------------
# The dialog
# ----------------------------------------------------------------------
def _info(width: int, height: int, precision: str = "exact"):
    return svg_doc.SvgSizeInfo(Size(width, height), precision)


def test_the_dialog_keeps_the_aspect_both_ways_and_returns_the_driven_side(qapp):
    dialog = SvgSizeDialog("d.svg", _info(30, 7))
    assert (dialog.width_box.value(), dialog.height_box.value()) == (30, 7)
    assert dialog.result_size() == SvgSize(width=30)

    # resvg's own answer: ceil(100 * 7 / 30), not round().
    dialog.width_box.setValue(100)
    assert dialog.height_box.value() == 24
    assert dialog.result_size() == SvgSize(width=100)

    dialog.height_box.setValue(14)
    assert dialog.width_box.value() == 60
    assert dialog.result_size() == SvgSize(height=14)


def test_a_tall_drawing_defaults_to_driving_its_height(qapp):
    assert SvgSizeDialog("d.svg", _info(7, 30)).result_size() == SvgSize(height=30)


def test_each_box_is_bounded_so_the_other_side_stays_under_the_cap(qapp):
    dialog = SvgSizeDialog("d.svg", _info(10, 100))
    assert dialog.height_box.maximum() == svg_doc.MAX_SIDE
    assert dialog.width_box.maximum() == svg_doc.MAX_SIDE // 10
    dialog.width_box.setValue(dialog.width_box.maximum())
    assert dialog.height_box.value() == svg_doc.MAX_SIDE


def test_the_drawn_note_names_the_cap_only_when_it_applied():
    assert drawn_note(_info(24, 24)) == "Drawn at 24 x 24"
    assert drawn_note(_info(100000, 10)) == (
        f"Drawn at 100000 x 10, fitted to {svg_doc.MAX_SIDE}"
    )
    assert drawn_note(_info(123455, 1236, "about")) == (
        f"Drawn at about 123455 x 1236, fitted to {svg_doc.MAX_SIDE}"
    )
    assert drawn_note(_info(1, 65536, "over")) == (
        f"Drawn over 65536 pixels tall, fitted to {svg_doc.MAX_SIDE}"
    )


def test_only_the_long_side_is_editable_when_the_short_one_cannot_drive(qapp):
    """Too thin for the short side to stay under the cap at 1 pixel, or an
    estimated size whose short-side maximum could let the long side past it."""
    thin = SvgSizeDialog("d.svg", _info(1, 65536, "over"))
    assert (thin.width_box.isEnabled(), thin.height_box.isEnabled()) == (False, True)
    assert thin.result_size() == SvgSize(height=svg_doc.MAX_SIDE)

    estimated = SvgSizeDialog("d.svg", _info(123455, 1236, "about"))
    assert estimated.width_box.isEnabled() and not estimated.height_box.isEnabled()

    exact = SvgSizeDialog("d.svg", _info(30, 7))
    assert exact.width_box.isEnabled() and exact.height_box.isEnabled()
