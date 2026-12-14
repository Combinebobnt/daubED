"""`daubed.ui.aim_row` on its own, behind a stub owner: target sliders,
the guide and result lines, the notes' priority and overflow, and when the
targets follow the region. The two real owners' own tests cover their
regions and solves."""

from __future__ import annotations

import pytest
from PyQt5.QtCore import Qt
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QDialog, QDialogButtonBox, QVBoxLayout

from daubed.core.target_solve import Solution, Stats
from daubed.ui import aim_row
from daubed.ui.aim_row import AimRow


class _Owner(QDialog):
    """A dialog holding one row, measuring `self.stats` and answering each
    Aim with `self.answer(target)`, a `Solution`."""

    def __init__(self, stats=None, answer=None, *, standing_note="") -> None:
        super().__init__()
        self.stats = stats or Stats("mean", 20.0, 40.0, 50.0)
        self.asked = []
        self.answer = answer or (lambda target: Solution(before=self.stats, after=self.stats))
        self.row = AimRow(
            lambda _kind: self.stats, self._aim, region_name=lambda: "the stub",
            standing_note=standing_note,
        )
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addWidget(self.row)
        layout.addWidget(buttons)

    def _aim(self, target):
        self.asked.append(target)
        solution = self.answer(target)
        self.row.refresh()
        return solution


@pytest.fixture(autouse=True)
def _expanded(monkeypatch):
    monkeypatch.setattr(AimRow, "expanded", True)


def _owner(**kwargs):
    return _Owner(**kwargs)


def _css(field):
    return field._gradient_css


# Target sliders


def test_slider_and_spin_stay_in_step_and_a_drag_ticks(qapp):
    owner = _owner()
    row = owner.row
    field = row.fields["saturation"]
    field.slider.setValue(73)
    assert field.spin.value() == 73 and row.ticks["saturation"].isChecked()
    row.spins["lightness"].setValue(12)
    assert row.fields["lightness"].slider.value() == 12
    owner.deleteLater()


def test_the_hue_target_wraps(qapp):
    owner = _owner()
    spin = owner.row.spins["hue"]
    spin.setValue(359)
    spin.stepBy(1)
    assert spin.value() == 0 and owner.row.fields["hue"].slider.value() == 0
    owner.deleteLater()


def test_only_the_hue_target_redraws_the_other_bars(qapp):
    owner = _owner()
    row = owner.row
    bars = {name: _css(row.fields[name]) for name in ("hue", "saturation", "lightness")}
    row.spins["saturation"].setValue(90)
    assert {name: _css(row.fields[name]) for name in bars} == bars
    row.spins["hue"].setValue(200)
    assert _css(row.fields["hue"]) == bars["hue"]
    assert _css(row.fields["saturation"]) != bars["saturation"]
    assert _css(row.fields["lightness"]) != bars["lightness"]
    owner.deleteLater()


def test_typing_into_an_unticked_target_ticks_it_and_aims_the_typed_value(qapp):
    owner = _owner()
    row = owner.row
    assert not row.ticks["lightness"].isChecked() and not row.aim_button.isEnabled()
    spin = row.spins["lightness"]
    spin.selectAll()
    QTest.keyClicks(spin, "87")
    assert row.ticks["lightness"].isChecked() and row.aim_button.isEnabled()
    row.aim_button.click()
    assert owner.asked[-1].lightness == 87.0
    owner.deleteLater()


@pytest.mark.parametrize("key", [Qt.Key_Return, Qt.Key_Enter])
def test_return_in_a_target_aims_the_typed_value_and_keeps_the_dialog_open(qapp, key):
    owner = _owner()
    owner.show()
    row = owner.row
    row.ticks["hue"].setChecked(True)
    spin = row.spins["hue"]
    spin.setKeyboardTracking(False)  # Half-typed: the text is not yet the value.
    spin.selectAll()
    QTest.keyClicks(spin, "123")
    QTest.keyClick(spin, key)
    assert owner.asked and owner.asked[-1].hue == 123.0
    assert owner.isVisible() and owner.result() == QDialog.Rejected
    owner.close()
    owner.deleteLater()


def test_return_with_aim_greyed_accepts_the_dialog(qapp):
    owner = _owner()
    owner.show()
    row = owner.row
    assert not row.aim_button.isEnabled()
    QTest.keyClick(row.spins["hue"], Qt.Key_Return)
    assert not owner.asked and owner.result() == QDialog.Accepted
    owner.deleteLater()


# Fills move slider and bars together


def test_every_fill_moves_the_slider_with_the_spin_and_redraws_the_bars(qapp):
    owner = _owner(stats=Stats("mean", 200.0, 30.0, 60.0))
    row = owner.row
    # The fill on expand.
    assert row.fields["hue"].slider.value() == 200 and row.spins["hue"].value() == 200
    tracked = _css(row.fields["saturation"])
    row.take_colour((0, 255, 0, 255))
    assert row.fields["hue"].slider.value() == 120
    assert row.fields["lightness"].slider.value() == row.spins["lightness"].value() == 50
    assert _css(row.fields["saturation"]) != tracked
    owner.stats = Stats("mean", 300.0, 10.0, 20.0)
    row.use_current()
    assert row.fields["hue"].slider.value() == 300
    assert row.fields["saturation"].slider.value() == 10
    owner.deleteLater()


# The guide and result lines


def test_the_second_line_guides_until_an_aim_and_again_after_a_tick_change(qapp):
    owner = _owner()
    row = owner.row
    assert row.figures.text().splitlines() == [
        "Now: hue 20 deg, saturation 40 %, lightness 50 %", aim_row.GUIDE_TICK
    ]
    assert row.region_label.full_text() == "of the stub"
    row.ticks["saturation"].setChecked(True)
    assert row.figures.text().splitlines()[1] == aim_row.GUIDE_AIM
    row.aim_button.click()
    assert row.figures.text().splitlines()[1].startswith("After Aim: ")
    row.ticks["hue"].setChecked(True)
    assert row.figures.text().splitlines()[1] == aim_row.GUIDE_AIM
    owner.deleteLater()


def test_the_result_says_what_was_asked_only_on_a_miss(qapp):
    reached = Stats("mean", 20.4, 61.0, 50.0)
    owner = _owner(answer=lambda target: Solution(after=reached))
    row = owner.row
    for name, value in (("hue", 21), ("saturation", 61)):
        row.ticks[name].setChecked(True)
        row.spins[name].setValue(value)
    row.aim_button.click()
    assert row.figures.text().splitlines()[1] == (
        "After Aim: hue 20 deg (asked 21), saturation 61 %"
    )
    owner.deleteLater()


# Notes


def _moved(before_saturation, after_saturation):
    before = Stats("mean", 20.0, before_saturation, 50.0)
    after = Stats("mean", 20.0, after_saturation, 60.0)
    return lambda target: Solution(before=before, after=after)


def _aim_lightness(owner, value=60):
    owner.row.ticks["lightness"].setChecked(True)
    owner.row.spins["lightness"].setValue(value)
    owner.row.aim_button.click()


def test_an_unticked_figure_the_aim_moved_gets_a_note_from_the_threshold(qapp):
    # Three units notes, two does not: a literal, so a changed threshold shows.
    owner = _owner(answer=_moved(29.0, 26.0))
    _aim_lightness(owner)
    assert owner.row.notes.text() == aim_row.moved_note("saturation", 29, 26)
    owner.deleteLater()
    owner = _owner(answer=_moved(29.0, 27.0))
    _aim_lightness(owner)
    assert owner.row.notes.text() == ""
    owner.deleteLater()


def test_notes_show_in_priority_order_and_the_rest_go_to_the_tooltip(qapp):
    solve_note = "A note the solve gave."
    standing = "A standing note true of every reading."

    def answer(target):
        return Solution(
            before=Stats("mean", 20.0, 29.0, 50.0),
            after=Stats("mean", 90.0, 10.0, 60.0),
            notes=(solve_note,),
        )

    owner = _owner(answer=answer, standing_note=standing)
    row = owner.row
    _aim_lightness(owner)
    notes = (
        solve_note,
        aim_row.moved_note("hue", 20, 90),
        aim_row.moved_note("saturation", 29, 10),
        standing,
    )
    assert row.notes.toolTip() == "\n".join(notes)
    shown = row.notes.text().splitlines()
    assert shown[0].startswith(solve_note)
    assert shown[-1].endswith(f"(+{len(notes) - len(shown)} more, hover)")
    assert len(shown) < len(notes)
    for line, note in zip(shown, notes):
        assert line.startswith(note)
    # A pick message replaces the notes and the tooltip.
    row._show_message(aim_row.PICK_PROMPT)
    assert row.notes.text() == aim_row.PICK_PROMPT and row.notes.toolTip() == ""
    owner.deleteLater()


def test_a_wrapping_note_counts_as_its_wrapped_lines(qapp):
    longest = max(aim_row.LONGEST_NOTES, key=len)
    owner = _owner(answer=lambda t: Solution(notes=(longest, longest)))
    _aim_lightness(owner)
    row = owner.row
    lines_one = aim_row._reserved_height(row.notes, (longest,), row._width)
    if 2 * lines_one - 2 > row.notes.maximumHeight():
        assert row.notes.text().startswith(longest) and row.notes.toolTip()
    else:
        assert row.notes.toolTip() == ""
    owner.deleteLater()


def test_a_long_first_note_is_shown_whole(qapp):
    longest = max(aim_row.LONGEST_NOTES, key=len)
    owner = _owner(answer=lambda t: Solution(notes=(longest, "Second.")))
    _aim_lightness(owner)
    row = owner.row
    assert row.notes.text().startswith(longest)
    # Marker included, it still fits the reserve.
    assert aim_row._reserved_height(row.notes, (row.notes.text(),), row._width) <= (
        row.notes.maximumHeight()
    )
    owner.deleteLater()


# Targets follow the region until taken over


def test_untouched_targets_follow_each_measurement(qapp):
    owner = _owner(stats=Stats("mean", 20.0, 40.0, 50.0))
    row = owner.row
    assert [row.spins[n].value() for n in ("hue", "saturation", "lightness")] == [20, 40, 50]
    assert not any(tick.isChecked() for tick in row.ticks.values())
    owner.stats = Stats("mean", 100.0, 70.0, 30.0)
    row.refresh()
    assert [row.spins[n].value() for n in ("hue", "saturation", "lightness")] == [100, 70, 30]
    owner.stats = Stats("mean", 110.0, 75.0, 35.0)
    row.measure_combo.setCurrentIndex(1)
    assert row.spins["hue"].value() == 110
    assert not row.touched
    owner.deleteLater()


@pytest.mark.parametrize("take", ["tick", "edit"])
def test_taken_over_targets_stay_put(qapp, take):
    owner = _owner()
    row = owner.row
    if take == "tick":
        row.ticks["hue"].setChecked(True)
    else:
        row.spins["saturation"].setValue(77)
    held = [row.spins[n].value() for n in ("hue", "saturation", "lightness")]
    owner.stats = Stats("mean", 100.0, 70.0, 30.0)
    row.refresh()
    assert [row.spins[n].value() for n in ("hue", "saturation", "lightness")] == held
    owner.deleteLater()


def test_a_missed_aim_keeps_the_asked_value(qapp):
    owner = _owner(answer=lambda t: Solution(after=Stats("mean", 20.0, 40.0, 55.0)))
    _aim_lightness(owner, 70)
    assert owner.row.spins["lightness"].value() == 70
    assert "(asked 70)" in owner.row.figures.text()
    owner.deleteLater()


# Heights


def _settled(owner):
    for _ in range(3):
        QTest.qWait(10)


def _assert_reserved_at_real_width(row):
    assert row._width == row.width()
    figures, notes = row.reserve_heights(row.width())
    assert (row.figures.height(), row.notes.height()) == (figures, notes)


def test_both_labels_reserve_at_the_real_width_when_shown_and_when_resized(qapp):
    owner = _owner()
    # Wider than the build-time width, so a reserve left there shows.
    owner.resize(owner.sizeHint().width() + 200, owner.sizeHint().height())
    owner.show()
    _settled(owner)
    row = owner.row
    _assert_reserved_at_real_width(row)
    owner.resize(owner.width() + 300, owner.height())
    _settled(owner)
    _assert_reserved_at_real_width(row)
    owner.close()
    owner.deleteLater()


def test_a_row_expanded_after_narrowing_reserves_at_its_new_width(qapp):
    owner = _owner()
    owner.show()
    _settled(owner)
    row = owner.row
    owner.resize(owner.width() + 500, owner.height())
    _settled(owner)
    row.toggle.setChecked(False)
    owner.resize(owner.minimumSizeHint().width(), owner.height())
    _settled(owner)
    row.toggle.setChecked(True)
    _settled(owner)
    _assert_reserved_at_real_width(row)
    owner.close()
    owner.deleteLater()


def test_a_dialog_opened_expanded_drops_to_its_size_hint_once(qapp):
    owner = _owner()
    # Laid out taller than it needs, as a first layout at the build-time width is.
    owner.row.figures.setFixedHeight(400)
    owner.show()
    _settled(owner)
    assert owner.height() == owner.sizeHint().height()
    # The user's own resize afterwards is kept.
    owner.resize(owner.width() + 120, owner.height() + 60)
    _settled(owner)
    assert owner.height() == owner.sizeHint().height() + 60
    owner.close()
    owner.deleteLater()
