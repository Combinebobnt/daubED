"""View > Tiling > Tiling Settings...: the dialog on its own."""

from __future__ import annotations

from dataclasses import replace

import pytest
from PyQt5.QtWidgets import QFormLayout

from daubed.core.geometry import (
    MAX_FILL_SEEDS,
    MAX_SYMMETRY_COPIES,
    NO_SYMMETRY,
    ORIGIN,
    LatticeAnchor,
    Size,
    Symmetry,
)
from daubed.ui.tiling_dialog import (
    LIMIT_FILL,
    NO_LIMIT,
    NO_OVERPAINT_TEXT,
    TilingDialog,
    edge_wrap_note,
)

TILED = Symmetry(tile_horizontal=True, tile_vertical=True)


@pytest.fixture
def make_dialog(qapp):
    made = []

    def build(symmetry=TILED, size=Size(64, 64), reach=4, **keywords):
        dialog = TilingDialog(symmetry, size, reach, **keywords)
        made.append(dialog)
        return dialog

    yield build
    for dialog in made:
        dialog.deleteLater()


def test_an_interval_of_zero_reads_as_the_image_size_and_maps_to_none(make_dialog):
    """`Symmetry` refuses an interval below 1, and None is what follows the
    image when it changes size."""
    dialog = make_dialog()
    assert dialog._across.text() == "Image width"
    assert dialog._down.text() == "Image height"
    assert dialog.result_symmetry() == TILED
    dialog._across.setValue(16)
    dialog._down.setValue(8)
    dialog._shift.setValue(4)
    assert dialog.result_symmetry() == Symmetry(
        tile_horizontal=True,
        tile_vertical=True,
        interval_horizontal=16,
        interval_vertical=8,
        shift=4,
    )
    dialog._across.setValue(0)
    assert dialog.result_symmetry().interval_horizontal is None


def test_the_dialog_opens_on_the_current_settings_and_keeps_the_toggles(make_dialog):
    current = Symmetry(horizontal=True, tile_horizontal=True, interval_horizontal=12, shift=3)
    dialog = make_dialog(current)
    assert (dialog._across.value(), dialog._down.value(), dialog._shift.value()) == (12, 0, 3)
    assert dialog.result_symmetry() == current


def _form_labels(dialog) -> dict[str, str]:
    form = dialog.layout().itemAt(0).layout()
    labels = {}
    for row in range(form.rowCount()):
        label = form.itemAt(row, QFormLayout.LabelRole)
        if label is not None:
            labels[label.widget().text()] = form.itemAt(row, QFormLayout.FieldRole).widget()
    return labels


def test_the_anchor_fields_span_the_image_and_have_their_own_mnemonics(make_dialog):
    dialog = make_dialog(size=Size(20, 13))
    labels = _form_labels(dialog)
    assert labels["Anchor &x"] is dialog._anchor_x
    assert labels["Anchor &y"] is dialog._anchor_y
    mnemonics = [text[text.index("&") + 1].lower() for text in labels]
    assert len(set(mnemonics)) == len(mnemonics), mnemonics
    assert (dialog._anchor_x.minimum(), dialog._anchor_x.maximum()) == (0, 19)
    assert (dialog._anchor_y.minimum(), dialog._anchor_y.maximum()) == (0, 12)
    assert dialog._anchor_x.isEnabled() and dialog._anchor_y.isEnabled()
    assert dialog._anchor_x.toolTip()
    empty = make_dialog(size=Size(0, 0))
    assert not empty._anchor_x.isEnabled() and not empty._anchor_y.isEnabled()


def test_the_anchor_is_placed_at_the_dialogs_size_and_the_origin_is_origin(make_dialog):
    size = Size(20, 13)
    dialog = make_dialog(size=size)
    assert dialog.result_symmetry().anchor is ORIGIN
    dialog._anchor_x.setValue(5)
    dialog._anchor_y.setValue(3)
    assert dialog.result_symmetry().anchor == LatticeAnchor(5, 3, size)
    assert dialog.result_symmetry().lattice_anchor(size) == (5, 3)
    dialog._anchor_x.setValue(0)
    dialog._anchor_y.setValue(0)
    assert dialog.result_symmetry().anchor is ORIGIN
    assert dialog.result_symmetry() == TILED


def test_the_dialog_opens_on_the_anchor_at_its_own_size_only(make_dialog):
    anchored = replace(TILED, anchor=LatticeAnchor(5, 3, Size(20, 13)))
    here = make_dialog(anchored, size=Size(20, 13))
    assert (here._anchor_x.value(), here._anchor_y.value()) == (5, 3)
    assert here.result_symmetry() == anchored
    elsewhere = make_dialog(anchored, size=Size(30, 13))
    assert (elsewhere._anchor_x.value(), elsewhere._anchor_y.value()) == (0, 0)


# Control: `result_symmetry` always placing the fields' values, red: OK after a
# crop would store the origin and undoing the crop could not bring it back.
def test_an_anchor_left_untouched_at_another_size_survives_ok(make_dialog):
    anchored = replace(TILED, anchor=LatticeAnchor(5, 3, Size(20, 13)))
    cropped = make_dialog(anchored, size=Size(10, 10))
    cropped._shift.setValue(2)
    assert cropped.result_symmetry().anchor == anchored.anchor
    assert cropped.result_symmetry().lattice_anchor(Size(20, 13)) == (5, 3)
    cropped._anchor_x.setValue(4)
    assert cropped.result_symmetry().anchor == LatticeAnchor(4, 0, Size(10, 10))


def test_a_copy_count_of_zero_reads_as_unlimited_and_maps_to_none(make_dialog):
    """`Symmetry` refuses a count below 1, so 0 is the special value."""
    dialog = make_dialog()
    labels = _form_labels(dialog)
    assert labels["Co&pies across"] is dialog._count_across
    assert labels["Copi&es down"] is dialog._count_down
    assert dialog._count_across.text() == dialog._count_down.text() == "Unlimited"
    assert dialog._count_across.toolTip() and dialog._count_down.toolTip()
    assert dialog.result_symmetry() == TILED
    dialog._count_across.setValue(3)
    dialog._count_down.setValue(2)
    assert dialog.result_symmetry() == replace(TILED, count_horizontal=3, count_vertical=2)
    dialog._count_across.setValue(0)
    assert dialog.result_symmetry().count_horizontal is None
    counted = replace(TILED, count_horizontal=4)
    reopened = make_dialog(counted)
    assert (reopened._count_across.value(), reopened._count_down.value()) == (4, 0)
    assert reopened.result_symmetry() == counted


def test_the_copies_line_follows_a_count(make_dialog):
    """Interval 1 on 64x64 is far past the stroke limit; a run of 2 by 2 is
    four copies, under it."""
    dialog = make_dialog(size=Size(64, 64), reach=4)
    dialog._across.setValue(1)
    dialog._down.setValue(1)
    assert "paints nothing" in dialog.copies_text()
    dialog._count_across.setValue(2)
    dialog._count_down.setValue(2)
    count = dialog.result_symmetry().copy_bound(Size(64, 64), 4)
    assert count <= 4, "the premise"
    assert dialog.copies_text().startswith(f"Up to {count} copies a dab")
    assert "paints nothing" not in dialog.copies_text()


# Control: `_refresh_copies` without the `no_overpaint` branch counts copies: red.
def test_under_no_overpainting_the_copies_line_says_painting_makes_none(make_dialog):
    """One line in place of the count, the edge note dropped with it (nothing
    wraps either), whatever the fields say; Tiling off still says so first.
    The symmetry OK hands back keeps the mode."""
    dialog = make_dialog(Symmetry(tile_horizontal=True), reach=4, no_overpaint=True)
    assert dialog.copies_text() == NO_OVERPAINT_TEXT
    dialog._across.setValue(1)
    dialog._count_down.setValue(2)
    assert dialog.copies_text() == NO_OVERPAINT_TEXT
    dialog._across.setValue(70)
    assert dialog.copies_text() == NO_OVERPAINT_TEXT
    assert dialog.result_symmetry().tile_horizontal is True
    assert make_dialog(NO_SYMMETRY, no_overpaint=True).copies_text().startswith(
        "Tiling is off"
    )
    assert make_dialog(Symmetry(tile_horizontal=True), reach=4).copies_text().startswith(
        "Up to "
    )


# Control: `edge_wrap_note` without the count branch formats "None px
# across" for a count of 1 and names the interval for a longer run: red.
def test_edge_wrap_note_names_a_count_first_and_never_a_missing_period():
    """A finite axis never wraps, and the count is why, even at an interval
    that divides the image. A count of 1 has no period to name."""
    square = Size(64, 64)
    for count in (1, 3):
        across = Symmetry(tile_horizontal=True, interval_horizontal=16, count_horizontal=count)
        assert edge_wrap_note(across, square, (True, True)) == (
            f"Left and right edges won't wrap: copies are limited to {count} across."
        )
        down = Symmetry(tile_vertical=True, count_vertical=count)
        assert edge_wrap_note(down, square, (True, True)) == (
            f"Top and bottom edges won't wrap: copies are limited to {count} down."
        )
        assert "None" not in edge_wrap_note(
            replace(TILED, count_horizontal=count, count_vertical=count), square, (True, True)
        )


# Control: dropping the `grow_to_fit` call leaves the dialog at its opening height
# with the grown line clipped: red.
def test_the_dialog_grows_when_the_copies_line_gains_a_line(make_dialog, qapp):
    dialog = make_dialog(Symmetry(tile_horizontal=True), size=Size(128, 64), reach=0)
    dialog.show()
    qapp.processEvents()
    opened = dialog.height()
    dialog._across.setValue(20)
    dialog._count_across.setValue(3)
    qapp.processEvents()
    layout = dialog.layout()
    assert "limited to 3 across" in dialog.copies_text()
    assert layout.totalHeightForWidth(dialog.width()) > opened, "the premise"
    assert dialog.height() >= layout.totalHeightForWidth(dialog.width())
    dialog.hide()


def test_the_copies_line_follows_the_fields(make_dialog):
    """`copy_bound` for the fields as they stand, and a warning past the
    limit, where a stroke would paint nothing."""
    dialog = make_dialog(size=Size(64, 64), reach=4)
    first = dialog.copies_text()
    assert first.startswith(f"Up to {TILED.copy_bound(Size(64, 64), 4)} copies a dab")
    assert str(MAX_SYMMETRY_COPIES) in first
    dialog._across.setValue(16)
    expected = dialog.result_symmetry().copy_bound(Size(64, 64), 4)
    assert dialog.copies_text().startswith(f"Up to {expected} copies a dab")
    assert "paints nothing" not in dialog.copies_text()
    dialog._down.setValue(1)
    assert dialog.result_symmetry().copy_bound(Size(64, 64), 4) > MAX_SYMMETRY_COPIES
    assert "paints nothing" in dialog.copies_text()


# Control: the Fill's line counting at the brush's reach, or against the
# stroke limit: red.
def test_the_fills_copies_line_counts_its_click_against_the_fill_limit(make_dialog):
    """A click's copies, `copy_bound` at reach 0 whatever reach is passed,
    against `MAX_FILL_SEEDS`, with the warning only past it. Interval 1 on
    64x64 is 4096 copies; interval 2 is 1089, past the stroke limit but not
    the Fill's."""
    dialog = make_dialog(size=Size(64, 64), reach=4, limit=LIMIT_FILL)
    dialog._across.setValue(2)
    dialog._down.setValue(2)
    count = dialog.result_symmetry().copy_bound(Size(64, 64), 0)
    assert MAX_SYMMETRY_COPIES < count < MAX_FILL_SEEDS, "the premise"
    assert dialog.copies_text() == f"Up to {count} copies a fill, limit {MAX_FILL_SEEDS}."
    dialog._across.setValue(1)
    dialog._down.setValue(1)
    count = dialog.result_symmetry().copy_bound(Size(64, 64), 0)
    assert count > MAX_FILL_SEEDS, "the premise"
    assert dialog.copies_text() == (
        f"Up to {count} copies a fill, limit {MAX_FILL_SEEDS}. "
        "Over the limit, a fill paints nothing, but a global fill "
        "(Match on Global, or a Shift+click) makes no copies and "
        "still works."
    )


def test_a_tool_with_no_copy_limit_says_so(make_dialog):
    """Shapes, Line/Curve, Text and Gradient: no count, at any interval."""
    dialog = make_dialog(reach=0, limit=NO_LIMIT)
    assert dialog.copies_text() == "This tool repeats with no copy limit."
    dialog._across.setValue(1)
    assert dialog.copies_text() == "This tool repeats with no copy limit."
    assert "Tiling is off" in make_dialog(Symmetry(), reach=0, limit=NO_LIMIT).copies_text()


def test_the_copies_line_says_why_it_has_no_count(make_dialog):
    assert "Tiling is off" in make_dialog(Symmetry()).copies_text()
    assert "painting tool" in make_dialog(reach=None).copies_text()
    assert "Open an image" in make_dialog(size=Size(0, 0)).copies_text()


def test_edge_wrap_note_names_the_number_that_stops_each_axis():
    """One sentence per unwrapped axis, consequence first; nothing for an
    axis that wraps, is untiled, or is not asked about."""
    square = Size(64, 64)
    across = edge_wrap_note(
        Symmetry(tile_horizontal=True, interval_horizontal=70), square, (True, True)
    )
    assert across.startswith("Left and right edges won't wrap:")
    assert "70 px across" in across and "64 px width" in across
    down = edge_wrap_note(Symmetry(tile_vertical=True, interval_vertical=70), square, (True, True))
    assert down.startswith("Top and bottom edges won't wrap:")
    assert "70 px down" in down and "64 px height" in down
    sheared = Symmetry(
        tile_horizontal=True, tile_vertical=True,
        interval_horizontal=16, interval_vertical=16, shift=5,
    )
    shift = edge_wrap_note(sheared, square, (True, True))
    assert shift.startswith("Top and bottom edges won't wrap:") and "5 px shift" in shift
    both = Symmetry(
        tile_horizontal=True, tile_vertical=True,
        interval_horizontal=70, interval_vertical=70,
    )
    assert edge_wrap_note(both, square, (True, True)) == " ".join(
        [
            edge_wrap_note(both, square, (True, False)),
            edge_wrap_note(both, square, (False, True)),
        ]
    )
    for quiet in (
        Symmetry(tile_horizontal=True, tile_vertical=True, interval_horizontal=16),
        TILED,
        replace(sheared, shift=4),  # 4 rows x 4 = 16, whole periods
        Symmetry(interval_horizontal=70),  # untiled
    ):
        assert edge_wrap_note(quiet, square, (True, True)) == "", quiet
    assert edge_wrap_note(both, square, (False, False)) == ""


# Control: dropping the note's append from `_refresh_copies` leaves the
# across-70 line without it: red.
def test_the_copies_line_says_when_the_edges_stop_wrapping(make_dialog):
    dialog = make_dialog(Symmetry(tile_horizontal=True))
    assert "won't wrap" not in dialog.copies_text()
    dialog._across.setValue(70)
    assert "Left and right edges won't wrap" in dialog.copies_text()
    assert "Tiling Settings" not in dialog.copies_text()
    dialog._across.setValue(16)
    assert "won't wrap" not in dialog.copies_text()
    off = make_dialog(Symmetry(interval_horizontal=70))
    assert "won't wrap" not in off.copies_text()
