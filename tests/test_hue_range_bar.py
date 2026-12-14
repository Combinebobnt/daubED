"""`HueRangeBar`: geometry, hit-testing across 0, and what a drag reports.

Colour assertions are structural (pixels compared with each other, or a hue
strip column's dominant channel), never against a palette role, so the
session's leftover theme cannot decide a result.
"""

from __future__ import annotations

import numpy as np
import pytest
from PyQt5.QtCore import QEvent, QPoint, QPointF, Qt
from PyQt5.QtGui import QMouseEvent
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication

from daubed.ui.hue_range_bar import (
    CORE,
    CORE_END,
    CORE_START,
    FALLOFF_END,
    FALLOFF_START,
    SPECTRUM,
    BandRangeBar,
    HueRangeBar,
    banded_spectrum,
)

REDS = (345, 15, 30, 30)
GREENS = (105, 135, 30, 30)


def _bar(bounds=REDS) -> HueRangeBar:
    bar = HueRangeBar()
    bar.resize(bar.sizeHint())
    bar.set_bounds(*bounds)
    return bar


def _core_y(bar: HueRangeBar) -> int:
    return bar.SPECTRUM_HEIGHT + bar.BAND_HEIGHT // 2


def _falloff_y(bar: HueRangeBar) -> int:
    return bar.height() - 3


def _drag(bar: HueRangeBar, y: int, *angles: float) -> list[tuple[int, int, int, int]]:
    """Press at the first angle, move through the rest, release; the reports."""
    reports = []
    bar.bounds_dragged.connect(lambda *b: reports.append(b))
    points = [QPoint(round(bar.x_for_angle(angle)), y) for angle in angles]
    QTest.mousePress(bar, Qt.LeftButton, Qt.NoModifier, points[0])
    for point in points[1:]:
        # Sent directly: `QTest.mouseMove` moves the real cursor, which reaches
        # no widget that has not been shown.
        move = QMouseEvent(
            QEvent.MouseMove, QPointF(point), Qt.NoButton, Qt.LeftButton, Qt.NoModifier
        )
        QApplication.sendEvent(bar, move)
    QTest.mouseRelease(bar, Qt.LeftButton, Qt.NoModifier, points[-1])
    return reports


def test_angle_and_x_round_trip(qapp):
    bar = _bar()
    for angle in (0, 1, 179.5, 359, 360):
        assert bar.angle_for_x(bar.x_for_angle(angle)) == pytest.approx(angle)
    assert bar.x_for_angle(0) == bar.MARGIN
    assert bar.x_for_angle(360) == pytest.approx(bar.width() - bar.MARGIN)


def test_set_bounds_reduces_angles_and_clamps_widths(qapp):
    bar = _bar((-15, 375, -5, 400))
    assert bar.bounds() == (345, 15, 0, 180)


def test_the_markers_of_a_range_straddling_0_sit_at_both_ends(qapp):
    bar = _bar(REDS)
    assert bar.marker_angles() == {
        FALLOFF_START: 315,
        CORE_START: 345,
        CORE_END: 15,
        FALLOFF_END: 45,
    }


def test_a_range_straddling_0_hit_tests_as_core_on_both_ends(qapp):
    bar = _bar(REDS)
    y = _core_y(bar)
    assert bar.part_at(bar.x_for_angle(355), y) == CORE
    assert bar.part_at(bar.x_for_angle(5), y) == CORE
    assert bar.part_at(bar.x_for_angle(180), y) is None
    assert bar.part_at(bar.x_for_angle(30), y) is None


def test_a_core_drag_on_either_side_of_0_moves_both_edges_of_reds(qapp):
    for press in (355, 5):
        bar = _bar(REDS)
        # +5 from 355 is the strip's right end; the pointer cannot go past it.
        reports = _drag(bar, _core_y(bar), press, press + 5)
        assert reports, f"a press at {press} took nothing"
        assert reports[-1] == (350, 20, 30, 30)


def test_a_core_drag_moves_both_edges_and_keeps_the_widths(qapp):
    bar = _bar(GREENS)
    reports = _drag(bar, _core_y(bar), 120, 140)
    assert reports[-1] == (125, 155, 30, 30)


def test_a_core_drag_can_carry_a_range_across_0(qapp):
    bar = _bar(GREENS)
    reports = _drag(bar, _core_y(bar), 120, 10)
    assert reports[-1] == (355, 25, 30, 30)


def test_a_core_edge_drag_moves_only_that_edge(qapp):
    bar = _bar(GREENS)
    assert _drag(bar, _core_y(bar), 105, 95)[-1] == (95, 135, 30, 30)
    bar = _bar(GREENS)
    assert _drag(bar, _core_y(bar), 135, 150)[-1] == (105, 150, 30, 30)


def test_a_falloff_drag_reports_a_width_clamped_to_0_and_180(qapp):
    bar = _bar(GREENS)
    y = _falloff_y(bar)
    assert bar.part_at(bar.x_for_angle(75), y) == FALLOFF_START
    assert _drag(bar, y, 75, 60)[-1] == (105, 135, 45, 30)
    bar = _bar(GREENS)
    assert _drag(bar, y, 75, 0)[-1] == (105, 135, 105, 30)
    bar = _bar((200, 230, 30, 30))
    assert _drag(bar, y, 170, 0)[-1] == (200, 230, 180, 30)
    bar = _bar(GREENS)
    assert _drag(bar, y, 75, 130)[-1] == (105, 135, 0, 30)
    bar = _bar(GREENS)
    assert _drag(bar, y, 165, 360)[-1] == (105, 135, 30, 180)
    bar = _bar(GREENS)
    assert _drag(bar, y, 165, 100)[-1] == (105, 135, 30, 0)


def test_a_falloff_at_0_is_still_reachable_under_its_core_edge(qapp):
    bar = _bar((105, 135, 0, 0))
    x = bar.x_for_angle(105)
    assert bar.part_at(x, _falloff_y(bar)) == FALLOFF_START
    assert bar.part_at(x, _core_y(bar)) == CORE_START
    assert _drag(bar, _falloff_y(bar), 105, 90)[-1] == (105, 135, 15, 0)


def test_coincident_core_edges_part_towards_the_side_pressed(qapp):
    bar = _bar((120, 120, 30, 30))
    x = bar.x_for_angle(120)
    assert bar.part_at(x - 2, _core_y(bar)) == CORE_START
    assert bar.part_at(x + 2, _core_y(bar)) == CORE_END


def test_a_drag_reports_the_bounds_but_leaves_the_range_to_its_owner(qapp):
    bar = _bar(REDS)
    reports = _drag(bar, _core_y(bar), 5, 25)
    assert reports[-1] == (5, 35, 30, 30)
    assert bar.bounds() == REDS
    bar.grab()


def test_an_owner_writing_back_mid_drag_does_not_compound_the_travel(qapp):
    bar = _bar(GREENS)
    bar.bounds_dragged.connect(bar.set_bounds)
    _drag(bar, _core_y(bar), 120, 125, 130, 140)
    assert bar.bounds() == (125, 155, 30, 30)


def test_a_press_alone_reports_nothing_and_off_centre_does_not_jump(qapp):
    # 108 is within grab reach of the core start at 105, 3 pixels off it.
    bar = _bar(GREENS)
    reports = []
    bar.bounds_dragged.connect(lambda *b: reports.append(b))
    press = QPoint(round(bar.x_for_angle(108)), _core_y(bar))
    QTest.mousePress(bar, Qt.LeftButton, Qt.NoModifier, press)
    assert reports == []
    QApplication.sendEvent(
        bar,
        QMouseEvent(
            QEvent.MouseMove,
            QPointF(bar.x_for_angle(118), _core_y(bar)),
            Qt.NoButton,
            Qt.LeftButton,
            Qt.NoModifier,
        ),
    )
    assert reports[-1] == (115, 135, 30, 30)
    # A press left unreleased stays held app-wide and turns a later test's hover into a drag.
    QTest.mouseRelease(bar, Qt.LeftButton, Qt.NoModifier, press)


def test_a_press_off_the_range_or_with_the_right_button_takes_nothing(qapp):
    bar = _bar(GREENS)
    assert _drag(bar, _core_y(bar), 250, 270) == []
    reports = []
    bar.bounds_dragged.connect(lambda *b: reports.append(b))
    press = QPoint(round(bar.x_for_angle(120)), 20)
    QTest.mousePress(bar, Qt.RightButton, Qt.NoModifier, press)
    QApplication.sendEvent(
        bar,
        QMouseEvent(
            QEvent.MouseMove,
            QPointF(bar.x_for_angle(140), 20),
            Qt.NoButton,
            Qt.RightButton,
            Qt.NoModifier,
        ),
    )
    assert reports == []
    QTest.mouseRelease(bar, Qt.RightButton, Qt.NoModifier, press)


def _pixel(image, bar, angle, y):
    return image.pixelColor(round(bar.x_for_angle(angle)), y).rgb()


def test_the_spectrum_is_the_hue_circle(qapp):
    bar = _bar(GREENS)
    image = bar.grab().toImage()
    y = bar.SPECTRUM_HEIGHT // 2
    for angle, channel in ((2, 0), (120, 1), (240, 2), (358, 0)):
        colour = image.pixelColor(round(bar.x_for_angle(angle)), y)
        rgb = (colour.red(), colour.green(), colour.blue())
        assert max(range(3), key=lambda i: rgb[i]) == channel, (angle, rgb)


def test_a_range_straddling_0_draws_its_core_at_both_ends(qapp):
    bar = _bar(REDS)
    image = bar.grab().toImage()
    y = _core_y(bar)
    core = _pixel(image, bar, 350, y)
    assert _pixel(image, bar, 5, y) == core
    empty = _pixel(image, bar, 180, y)
    assert core != empty
    wing = _pixel(image, bar, 330, y)
    assert wing not in (core, empty)
    assert _pixel(image, bar, 30, y) == wing
    assert _pixel(image, bar, 60, y) == empty


def test_a_mid_hue_range_draws_only_where_it_is(qapp):
    bar = _bar(GREENS)
    image = bar.grab().toImage()
    y = _core_y(bar)
    core = _pixel(image, bar, 120, y)
    assert _pixel(image, bar, 3, y) != core
    assert _pixel(image, bar, 350, y) != core
    assert _pixel(image, bar, 3, y) == _pixel(image, bar, 350, y)


def test_centring_reds_draws_its_core_in_one_piece(qapp):
    bar = _bar(REDS)
    views = []
    bar.view_changed.connect(views.append)
    bar.centre_on_range()
    assert bar.view_start() == 180 and views == [180]
    assert bar.x_for_hue(0) == pytest.approx(bar.x_for_angle(360))
    image = bar.grab().toImage()
    y = _core_y(bar)
    core = image.pixelColor(round(bar.x_for_hue(0)), y).rgb()
    runs, inside = 0, False
    for x in range(bar.MARGIN, bar.width() - bar.MARGIN):
        now = image.pixelColor(x, y).rgb() == core
        runs += now and not inside
        inside = now
    assert runs == 1
    # The rotated spectrum still puts each hue at its own place.
    colour = image.pixelColor(round(bar.x_for_hue(240)), bar.SPECTRUM_HEIGHT // 2)
    assert colour.blue() > max(colour.red(), colour.green())


def test_a_release_recentres_a_range_dragged_near_the_edge(qapp):
    bar = _bar(GREENS)
    bar.bounds_dragged.connect(bar.set_bounds)
    views = []
    bar.view_changed.connect(views.append)
    _drag(bar, _core_y(bar), 120, 40)
    assert bar.bounds() == (25, 55, 30, 30)
    assert views == [(40 - 180) % 360]


def test_a_release_leaves_a_range_well_inside_or_too_wide_alone(qapp):
    bar = _bar(GREENS)
    bar.bounds_dragged.connect(bar.set_bounds)
    views = []
    bar.view_changed.connect(views.append)
    _drag(bar, _core_y(bar), 120, 150)
    bar.recentre_if_clipped()
    wide = _bar((10, 300, 30, 20))
    wide.view_changed.connect(views.append)
    wide.recentre_if_clipped()
    assert views == []


def test_a_core_drag_past_the_widget_edge_keeps_reporting(qapp):
    bar = _bar(GREENS)
    reports = _drag(bar, _core_y(bar), 120, 359, 380, 400)
    assert reports[-1] == ((105 + 280) % 360, (135 + 280) % 360, 30, 30)


def test_a_start_dragged_past_the_end_swaps_and_the_next_move_drags_the_end(qapp):
    bar = _bar((100, 130, 20, 10))
    reports = _drag(bar, _core_y(bar), 100, 150, 170)
    assert reports[-2] == (130, 150, 20, 10)
    assert reports[-1] == (130, 170, 20, 10)


def test_an_end_dragged_past_the_start_swaps(qapp):
    bar = _bar((100, 130, 20, 10))
    reports = _drag(bar, _core_y(bar), 130, 80, 60)
    assert reports[-2] == (80, 100, 20, 10)
    assert reports[-1] == (60, 100, 20, 10)


def test_a_widening_core_edge_stops_one_short_of_a_full_turn(qapp):
    bar = _bar((100, 130, 0, 0))
    bar.set_view_start(0)
    reports = _drag(bar, _core_y(bar), 130, 300, 500)
    assert reports[-1] == (100, (100 + 359) % 360, 0, 0)


def test_tooltips_name_each_part(qapp):
    bar = _bar(GREENS)
    bar.label = "Greens"
    core, falloff = _core_y(bar), _falloff_y(bar)
    assert bar.tooltip_at(bar.x_for_angle(105), core) == "Start of Greens: 105 deg"
    assert bar.tooltip_at(bar.x_for_angle(135), core) == "End of Greens: 135 deg"
    assert bar.tooltip_at(bar.x_for_angle(75), falloff) == "Falloff before start: 30 deg"
    assert bar.tooltip_at(bar.x_for_angle(165), falloff) == "Falloff after end: 30 deg"
    assert bar.tooltip_at(bar.x_for_angle(120), core) == "Drag to move the whole range"
    assert bar.tooltip_at(bar.x_for_angle(250), core) == ""


def test_start_and_end_brackets_point_into_the_core(qapp):
    """At the bottom foot row the column 3 px inside each edge carries the
    foot's ink, which the core's middle row there does not; 3 px outside, the
    foot row matches the middle row: no foot."""
    bar = _bar(GREENS)
    image = bar.grab().toImage()
    foot_y = round(bar._band_bottom()) - 1
    mid_y = _core_y(bar)
    start, end = round(bar.x_for_angle(105)), round(bar.x_for_angle(135))
    ink = image.pixelColor(start + 3, foot_y).rgb()
    assert image.pixelColor(end - 3, foot_y).rgb() == ink
    assert image.pixelColor(start + 3, mid_y).rgb() != ink
    for x in (start - 3, end + 3):
        assert image.pixelColor(x, foot_y).rgb() == image.pixelColor(x, mid_y).rgb()


def _band(bounds=(20, 60, 10, 10)) -> BandRangeBar:
    bar = BandRangeBar("lightness")
    bar.resize(bar.sizeHint())
    bar.set_bounds(*bounds)
    return bar


def test_a_band_edge_dragged_past_the_other_swaps_and_ends_clamp(qapp):
    bar = _band()
    assert _drag(bar, _core_y(bar), 20, 70)[-1] == (60, 70, 10, 10)
    bar = _band()
    assert _drag(bar, _core_y(bar), 60, 0, -40)[-1] == (0, 20, 10, 10)
    bar = _band()
    assert _drag(bar, _core_y(bar), 40, 90)[-1] == (60, 100, 10, 10)


def test_a_band_falloff_clamps_and_stays_grabbable_past_the_end(qapp):
    bar = _band((0, 50, 20, 10))
    y = _falloff_y(bar)
    assert bar.part_at(bar.x_for_angle(0) - 2, y) == FALLOFF_START
    assert _drag(bar, y, 60, 300)[-1] == (0, 50, 20, 100)
    bar = _band((0, 50, 20, 10))
    assert _drag(bar, y, 60, 0)[-1] == (0, 50, 20, 0)


def test_band_tooltips_name_the_band(qapp):
    bar = _band()
    bar.label = "Reds"
    assert (
        bar.tooltip_at(bar.x_for_angle(20), _core_y(bar)) == "Low end of Reds lightness band: 20 %"
    )
    assert bar.tooltip_at(bar.x_for_angle(70), _falloff_y(bar)) == "Falloff above: 10 %"


def test_banded_spectrum_is_spectrum_itself_when_unlimited(qapp):
    assert banded_spectrum((0, 100), (0, 100)) is SPECTRUM
    dark = banded_spectrum((0, 100), (0, 20)).astype(int)
    assert dark.max() <= round(0.4 * 255) + 1
    assert np.all(dark.max(axis=1) - dark.min(axis=1) <= round(0.4 * 255) + 1)
    pale = banded_spectrum((0, 30), (0, 100)).astype(int)
    chroma = pale.max(axis=1) - pale.min(axis=1)
    assert np.all((chroma < 0.3 * 255) & (chroma >= 0.29 * 255))


def test_centring_takes_the_falloffs_into_account(qapp):
    """Reds with falloffs 180 and 0 is 210 wide: centred on the core alone,
    its left falloff would wrap round the seam."""
    bar = _bar((345, 15, 180, 0))
    bar.centre_on_range()
    assert bar.view_start() == (165 + 105 - 180) % 360
    views = []
    bar.view_changed.connect(views.append)
    bar.recentre_if_clipped()
    assert views == []
