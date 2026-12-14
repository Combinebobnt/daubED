"""The Colours dock's sliders, and the colour wheel the picker dialog uses.

The wheel generates an image from scratch, so it gets sampled rather than
eyeballed: the tests assert what colour is where, and that the analytic
hue/saturation it reports agrees with the pixel it shows. It is not in the
dock (the user's call after using it there); the dialog's own tests cover it
in place.

The sliders are two views of one colour, so most of what is asserted here is
that they agree: moving red moves hue, moving hue moves red, and neither ends
up showing something the swatch does not.
"""

from __future__ import annotations

import numpy as np
import pytest
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QPalette

from daubed.core.document import Document
from daubed.core.geometry import Size
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.ui import themes
from daubed.ui.colours_panel import (
    DEFAULT_PRIMARY,
    DEFAULT_SECONDARY,
    GRADIENT_KEYS,
    HEX_DEFAULT_TAIL,
    MIN_WHEEL,
    SLIDER_ROWS,
    SWATCH_TIPS,
    ColoursPanel,
    ColourWheel,
    TrackedColour,
    colour_at,
    hs_at,
    hsv_to_rgb,
    parse_hex_input,
    rgb_to_hsv,
    wheel_rgba,
)


@pytest.fixture
def panel(qapp):
    widget = ColoursPanel()
    yield widget
    widget.deleteLater()


@pytest.fixture
def live_panel(panel):
    """A panel with its controls enabled: a documentless one is disabled,
    and a disabled slider carries no groove gradient."""
    panel.set_document(_rgba())
    return panel


def _indexed() -> Document:
    entries = np.array([[0, 0, 0, 0], [255, 0, 0, 255]], dtype=np.uint8)
    return Document(
        size=Size(4, 4),
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=np.zeros((4, 4), np.uint8), name="Background")],
        palette=Palette(entries=entries, trns_length=2),
    )


def _rgba() -> Document:
    return Document(
        size=Size(4, 4),
        kind=PixelKind.RGBA8,
        layers=[Layer(pixels=np.zeros((4, 4, 4), np.uint8), name="Background")],
    )


# ----------------------------------------------------------------------
# The wheel image
# ----------------------------------------------------------------------


def test_the_wheel_is_a_disc_with_transparent_corners():
    """Transparent rather than filled, so the widget sits on whatever the
    desktop theme paints behind it rather than on a colour chosen here."""
    image = wheel_rgba(64, 255)
    assert image.shape == (64, 64, 4)
    assert image[32, 32, 3] == 255
    assert image[0, 0, 3] == 0
    assert image[63, 63, 3] == 0


def test_the_centre_is_unsaturated_and_the_rim_is_fully_saturated():
    """Saturation is the radius. Sampled rather than assumed: a wheel with the
    two swapped looks plausible in a screenshot and is unusable."""
    centre = colour_at(65, 255, 32, 32)
    assert min(centre) > 240  # white, whatever the hue there
    rim = colour_at(65, 255, 63, 32)
    assert rim[0] > 200 and rim[1] < 60 and rim[2] < 60  # red at angle zero


def test_hue_runs_round_the_disc():
    """Three points at 120 degrees apart should be the three primaries, which
    is the arrangement every editor of this kind uses."""
    size = 65
    # Sampled at the actual 120 degree spacing, not at the compass points: the
    # top of the wheel is 90 degrees, which is chartreuse rather than green,
    # and a test that expected green there would be asserting a wheel nobody
    # uses.
    assert colour_at(size, 255, 60, 32)[0] > 200  # 0 degrees: red
    green = colour_at(size, 255, 18, 7)  # 120 degrees
    assert green[1] > 200 and green[0] < 90
    blue = colour_at(size, 255, 18, 57)  # 240 degrees
    assert blue[2] > 200 and blue[0] < 90


def test_brightness_dims_the_whole_disc():
    bright = colour_at(65, 255, 63, 32)
    dim = colour_at(65, 100, 63, 32)
    assert max(dim) < max(bright)


def test_outside_the_disc_is_not_a_colour():
    """A corner click must not pick the nearest hue: the corners are not part
    of the control, and snapping would give a colour nobody aimed at."""
    assert colour_at(64, 255, 1, 1) is None


def test_the_generated_image_is_frozen_and_shared():
    first = wheel_rgba(48, 255)
    assert first is wheel_rgba(48, 255)
    assert not first.flags.writeable


#: Odd, so the centre is a whole pixel (48, 48), and above `MIN_WHEEL`.
WHEEL_EDGE = 97


@pytest.fixture
def wheel(qapp):
    widget = ColourWheel()
    widget.resize(WHEEL_EDGE, WHEEL_EDGE)
    assert widget._edge() == WHEEL_EDGE
    yield widget
    widget.deleteLater()


def test_the_widgets_image_is_qt_allocated_and_the_right_size(wheel):
    """The rule from AGENTS.md: Qt allocates, the buffer is wrapped once, and
    nothing writes to it again."""
    wheel.resize(MIN_WHEEL, MIN_WHEEL)
    image = wheel._ensure_image()
    assert image.width() == MIN_WHEEL
    assert image.height() == MIN_WHEEL
    assert wheel._ensure_image() is image  # not regenerated per paint

    wheel.set_value(128)
    assert wheel._ensure_image() is not image  # regenerated per value


def test_the_wheel_renders_at_device_pixels(wheel, monkeypatch):
    """At ratio 2 a logical-size image is upscaled and soft at the rim."""
    monkeypatch.setattr(wheel, "_ratio", lambda: 2.0)
    image = wheel._ensure_image()
    assert image.width() == image.height() == 2 * WHEEL_EDGE
    assert image.devicePixelRatio() == 2.0


@pytest.mark.parametrize(
    ("x", "y", "hue"), [(64, 32, 0), (32, 0, 90), (0, 32, 180), (32, 64, 270)]
)
def test_the_compass_points_are_the_quarter_hues_at_full_saturation(x, y, hue):
    assert hs_at(65, x, y) == (hue, 255)


def test_the_centre_has_no_saturation():
    assert hs_at(65, 32, 32)[1] == 0


@pytest.mark.parametrize(
    ("x", "y"), [(60, 30), (50, 10), (20, 15), (9, 40), (30, 60), (55, 50), (44, 33)]
)
def test_hs_at_agrees_with_the_rendered_pixel(x, y):
    """Within one step of each: the pixel is the same mapping, rounded to
    8-bit RGB, so only that rounding separates them."""
    hue, saturation = hs_at(65, x, y)
    seen_hue, seen_saturation, _ = rgb_to_hsv(colour_at(65, 255, x, y))
    assert min(abs(hue - seen_hue), 360 - abs(hue - seen_hue)) <= 1
    assert abs(saturation - seen_saturation) <= 1


@pytest.mark.parametrize(("hue", "saturation"), [(0, 255), (37, 200), (200, 90), (300, 30)])
def test_the_marker_sits_where_hs_at_reads_its_colour(wheel, hue, saturation):
    wheel.set_marker(hue, saturation)
    x, y = wheel.marker_position()
    seen_hue, seen_saturation = hs_at(WHEEL_EDGE, x, y)
    assert min(abs(hue - seen_hue), 360 - abs(hue - seen_hue)) <= 1
    assert abs(saturation - seen_saturation) <= 1


def _drag(wheel, points):
    """Press at the first point, move through the rest, release at the last.
    Moves are sent directly with the button held: `QTest.mouseMove` carries
    no buttons."""
    from PyQt5.QtCore import QEvent, QPoint
    from PyQt5.QtGui import QMouseEvent
    from PyQt5.QtTest import QTest
    from PyQt5.QtWidgets import QApplication

    QTest.mousePress(wheel, Qt.LeftButton, Qt.NoModifier, QPoint(*points[0]))
    try:
        for point in points[1:]:
            QApplication.sendEvent(
                wheel,
                QMouseEvent(
                    QEvent.MouseMove, QPoint(*point), Qt.NoButton, Qt.LeftButton, Qt.NoModifier
                ),
            )
    finally:
        QTest.mouseRelease(wheel, Qt.LeftButton, Qt.NoModifier, QPoint(*points[-1]))


def test_a_drag_past_the_rim_clamps_to_the_rim(wheel):
    """Overshooting the disc keeps tracking at full saturation along the
    cursor's angle, rather than freezing at the last point inside.

    Revert: make `mouseMoveEvent` ignore points outside the disc.
    """
    seen = []
    wheel.picked_hs.connect(lambda hue, saturation: seen.append((hue, saturation)))
    _drag(wheel, [(60, 48), (96, 48), (96, 0)])
    assert seen[-1] == (45, 255)
    assert len(seen) == 3


def test_a_press_outside_the_disc_picks_nothing(wheel):
    seen = []
    wheel.picked_hs.connect(lambda hue, saturation: seen.append((hue, saturation)))
    wheel.picked.connect(seen.append)
    _drag(wheel, [(1, 1), (60, 48)])
    assert seen == []


def test_the_wheel_takes_no_focus_and_names_itself(wheel):
    assert wheel.focusPolicy() == Qt.NoFocus
    assert wheel.accessibleName() == "Colour wheel"


# ----------------------------------------------------------------------
# The two colours
# ----------------------------------------------------------------------


def test_the_two_colours_start_black_and_white(panel):
    assert panel.primary_color == DEFAULT_PRIMARY
    assert panel.secondary_color == DEFAULT_SECONDARY
    assert panel.active_slot == 0


def test_setting_the_primary_announces_it(panel):
    """The window's tool context reads the property, and this is what tells it
    to refresh anything showing the colour."""
    seen = []
    panel.primary_changed.connect(seen.append)
    panel.set_primary((1, 2, 3, 4))
    assert panel.primary_color == (1, 2, 3, 4)
    assert seen == [(1, 2, 3, 4)]


def test_setting_the_secondary_does_not_announce_a_primary_change(panel):
    seen = []
    panel.primary_changed.connect(seen.append)
    panel.set_secondary((9, 9, 9, 255))
    assert panel.secondary_color == (9, 9, 9, 255)
    assert seen == []


def test_every_secondary_write_announces_it_and_a_primary_write_does_not(panel):
    """The setter (which the eyedropper's secondary pick uses), a slider and
    the hex box, each with the secondary slot active, announce once apiece.

    Revert: drop the `secondary_changed` emit from `_set_slot`.
    """
    seen = []
    panel.secondary_changed.connect(seen.append)

    panel.set_primary((1, 2, 3, 255))
    assert seen == []

    panel.set_secondary((9, 9, 9, 255))
    assert seen == [(9, 9, 9, 255)]

    panel.set_active_slot(1)
    panel.sliders["r"].setValue(40)
    assert seen[-1] == (40, 9, 9, 255)

    panel.hex_edit.setText("0A0B0CFF")
    panel.hex_edit.editingFinished.emit()
    assert seen[-1] == (10, 11, 12, 255)
    assert len(seen) == 3
    assert panel.primary_color == (1, 2, 3, 255)


def test_swapping_exchanges_them_and_announces(panel):
    """The panel's own half of the pair. The other consumer is the right
    mouse button, which reads `secondary_color` off this panel through the
    window's tool context rather than through anything here."""
    seen = []
    panel.set_primary((10, 20, 30, 255))
    panel.primary_changed.connect(seen.append)
    panel.swap()
    assert panel.primary_color == DEFAULT_SECONDARY
    assert panel.secondary_color == (10, 20, 30, 255)
    assert seen == [DEFAULT_SECONDARY]


def test_resetting_puts_both_slots_back_to_black_and_white(panel):
    panel.set_primary((10, 20, 30, 255))
    panel.set_secondary((200, 100, 50, 255))
    panel.reset_to_defaults()
    assert panel.primary_color == DEFAULT_PRIMARY
    assert panel.secondary_color == DEFAULT_SECONDARY


def test_resetting_announces_the_primary_colour(panel):
    seen = []
    panel.set_primary((10, 20, 30, 255))
    panel.primary_changed.connect(seen.append)
    panel.reset_to_defaults()
    assert seen == [DEFAULT_PRIMARY]


def test_resetting_uses_whatever_default_was_set_last(panel):
    """The window pushes a stored preference in through these two calls.
    `set_default_colours` in one call would need the *other* slot's current
    value threaded through just to leave it alone."""
    panel.set_default_primary((255, 136, 0, 255))
    panel.set_default_secondary((17, 34, 51, 255))
    panel.set_primary((1, 2, 3, 255))
    panel.set_secondary((4, 5, 6, 255))
    panel.reset_to_defaults()
    assert panel.primary_color == (255, 136, 0, 255)
    assert panel.secondary_color == (17, 34, 51, 255)


def test_resetting_recovers_hue_correctly(panel):
    """`reset_to_defaults` builds both slots' HSV from scratch. A slot's hue
    slider has to show the *new* colour's hue, not the one that used to live
    there."""
    panel.set_default_primary((0, 0, 255, 255))
    panel.set_primary((255, 0, 0, 255))
    panel.reset_to_defaults()
    assert panel.sliders["h"].value() == 240


def test_resetting_to_a_grey_default_shows_hue_zero(panel):
    """A grey keeps its remembered hue when set as RGB, so a reset that
    merely set the default on the old tracked colour would inherit the hue
    the slot had. The stock black primary is exactly that grey.

    Revert: make `reset_to_defaults` call `set_rgba` on the existing slots.
    """
    panel.set_primary((0, 0, 255, 255))
    assert panel.sliders["h"].value() == 240
    panel.reset_to_defaults()
    assert panel.primary_color == DEFAULT_PRIMARY
    assert [panel.sliders[key].value() for key in "hsv"] == [0, 0, 0]


def test_the_reset_button_is_disabled_on_an_indexed_document(panel):
    panel.set_document(_indexed())
    assert panel.reset_button.isEnabled() is False
    panel.set_document(_rgba())
    assert panel.reset_button.isEnabled() is True


def test_the_alpha_slider_edits_the_active_colour_only(panel):
    panel.set_primary((10, 20, 30, 255))
    panel.sliders["a"].setValue(120)
    assert panel.primary_color == (10, 20, 30, 120)
    assert panel.secondary_color == DEFAULT_SECONDARY


def test_the_readout_shows_the_active_colour(panel):
    panel.set_primary((255, 0, 128, 255))
    assert "#FF0080" in panel.readout.text()


# ----------------------------------------------------------------------
# Documents
# ----------------------------------------------------------------------


def test_everything_is_disabled_on_an_indexed_document_with_a_reason(panel):
    """Disabled rather than hidden, the treatment the Layers panel gives
    opacity and blend: a control that vanishes reads as a different program
    rather than as an inapplicable one."""
    panel.set_document(_indexed())
    for widget in (
        panel.primary,
        panel.secondary,
        panel.swap_button,
        *panel.sliders.values(),
    ):
        assert widget.isEnabled() is False
    assert "indexed" in panel.note.text()


def test_a_disabled_swatch_stops_painting_its_colour(panel):
    """**The defect this fixes**: a stylesheet background overrides the
    disabled palette, so a greyed swatch still painted with its colour looks
    exactly as live as an enabled one, which is what an indexed document
    looked like before."""
    panel.set_document(_rgba())
    panel.set_primary((200, 30, 30, 255))
    panel.show()
    centre = (panel.primary.width() // 2, panel.primary.height() // 2)
    live = panel.primary.grab().toImage()
    red, green, blue = ((live.pixel(*centre) >> shift) & 0xFF for shift in (16, 8, 0))
    assert (red, green, blue) == (200, 30, 30)

    panel.set_document(_indexed())
    greyed = panel.primary.grab().toImage()
    assert greyed != live
    assert greyed.pixel(*centre) != live.pixel(*centre)


def test_alpha_zero_and_alpha_255_of_the_same_colour_do_not_look_the_same(qapp):
    """**The defect this item fixes**: `_restyle` used to unpack
    `red, green, blue, _alpha = self._color` and never read `_alpha`, so a
    fully transparent held colour and a fully opaque one painted identically.
    Same discriminator `ColourSwatch`'s own test suite uses."""
    from daubed.ui.colours_panel import Swatch

    swatch = Swatch()
    swatch.resize(28, 20)
    try:
        swatch.set_color((255, 0, 0, 0))
        transparent = _rendered(swatch)
        swatch.set_color((255, 0, 0, 255))
        opaque = _rendered(swatch)
        assert transparent != opaque
        # A checker cell inside the transparent swatch must be grey, not red:
        # nothing of the stored RGB should show through at alpha 0.
        light_cell, dark_cell = (5, 4), (5 + 8, 4)
        assert transparent.pixel(*light_cell) != transparent.pixel(*dark_cell)
        for point in (light_cell, dark_cell):
            r, g, b = (
                (transparent.pixel(*point) >> shift) & 0xFF for shift in (16, 8, 0)
            )
            assert r == g == b, "a checker cell is grey, not tinted red"
    finally:
        swatch.deleteLater()


def _rendered(widget):
    from PyQt5.QtGui import QImage

    image = QImage(widget.size(), QImage.Format_ARGB32)
    image.fill(0)
    widget.render(image)
    return image


def test_a_half_transparent_colour_reads_as_a_tint_over_checks(qapp):
    """The case the checker-compositing change was actually about, not just
    the alpha 0/255 extremes above. A swatch that clamped alpha to fully
    opaque or fully transparent instead of genuinely blending would still pass
    the test above while failing this one."""
    from daubed.ui.colours_panel import Swatch

    swatch = Swatch()
    swatch.resize(28, 20)
    try:
        swatch.set_color((255, 0, 0, 128))
        half = _rendered(swatch)
        swatch.set_color((255, 0, 0, 0))
        clear = _rendered(swatch)
        swatch.set_color((255, 0, 0, 255))
        solid = _rendered(swatch)
        assert half != clear
        assert half != solid
        light_cell, dark_cell = (5, 4), (5 + 8, 4)
        # Still visibly red, and still visibly checked: neither extreme.
        red, _green, blue = (
            (half.pixel(*light_cell) >> shift) & 0xFF for shift in (16, 8, 0)
        )
        assert red > blue
        assert half.pixel(*light_cell) != half.pixel(*dark_cell)
    finally:
        swatch.deleteLater()


def test_a_disabled_swatchs_fill_follows_a_live_theme_switch(panel, qapp):
    """A disabled swatch's fill is the literal string `"palette(window)"`,
    which was measured **not** to repaint on its own the way a `QSlider`'s
    stylesheet does: unlike that slider, this needs an explicit restyle on
    `QEvent.PaletteChange`. Mainly a regression guard against the recursion
    trap that restyle triggered: `setStyleSheet` called from inside a
    `PaletteChange` handler re-delivers another one to the same widget, so an
    unguarded handler here would hang the test rather than fail it."""
    from daubed.ui.theme import apply_palette

    panel.set_document(_indexed())
    panel.show()
    qapp.processEvents()
    before = panel.primary.grab()

    apply_palette(qapp, "dark")
    qapp.processEvents()
    after = panel.primary.grab()

    assert before.toImage() != after.toImage()


def test_everything_is_live_on_a_truecolour_document(panel):
    panel.set_document(_rgba())
    for widget in (
        panel.primary,
        panel.secondary,
        panel.swap_button,
        *panel.sliders.values(),
    ):
        assert widget.isEnabled() is True
    assert panel.note.text() == ""


def test_the_colours_survive_a_document_change(panel):
    """An indexed sprite opened between two truecolour images must not
    silently reset the colour you were drawing with."""
    panel.set_document(_rgba())
    panel.set_primary((7, 8, 9, 255))
    panel.set_document(_indexed())
    panel.set_document(_rgba())
    assert panel.primary_color == (7, 8, 9, 255)


def test_with_nothing_open_the_panel_says_so(panel):
    panel.set_document(None)
    assert panel.note.text() == "No image open."
    assert panel.sliders["r"].isEnabled() is False


def _floor(panel) -> int:
    panel.layout().invalidate()
    panel.layout().activate()
    return panel.minimumSizeHint().height()


# Control: drop the `setVisible` in `_set_note`; the RGBA floor keeps the line.
def test_an_empty_note_gives_its_line_back(panel):
    """The note is empty exactly when this page is the one showing, and the
    favourites strip below it in the dock needs the line."""
    panel.set_document(_rgba())
    assert panel.note.isHidden()
    hidden = _floor(panel)
    panel.note.setVisible(True)
    assert _floor(panel) > hidden
    for document, text in ((None, "No image open."), (_indexed(), None)):
        panel.set_document(document)
        assert not panel.note.isHidden()
        assert panel.note.isVisibleTo(panel)
        if text is not None:
            assert panel.note.text() == text
        else:
            assert "indexed" in panel.note.text()


# ----------------------------------------------------------------------
# The sliders
# ----------------------------------------------------------------------


def test_there_is_one_slider_per_declared_row(panel):
    assert set(panel.sliders) == {key for key, *_ in SLIDER_ROWS}
    assert set(panel.slider_values) == set(panel.sliders)
    assert panel.sliders["h"].maximum() == 359
    # S and V are shown as a 0-100 percentage; only the display is rescaled,
    # the stored HSV value stays at RGB's own 0-255 precision.
    assert panel.sliders["s"].maximum() == 100
    assert panel.sliders["v"].maximum() == 100


def test_the_rgb_sliders_show_the_active_colour(panel):
    panel.set_primary((10, 20, 30, 40))
    assert [panel.sliders[key].value() for key in "rgba"] == [10, 20, 30, 40]


def test_moving_a_channel_moves_only_that_channel(panel):
    panel.set_primary((10, 20, 30, 255))
    panel.sliders["g"].setValue(200)
    assert panel.primary_color == (10, 200, 30, 255)


def test_rgb_and_hsv_are_two_views_of_one_colour(panel):
    """Moving one triple must move the other, or the panel shows two answers
    to the same question."""
    panel.set_primary((255, 0, 0, 255))
    assert [panel.sliders[key].value() for key in "hsv"] == [0, 100, 100]

    panel.sliders["h"].setValue(120)
    assert panel.primary_color == (0, 255, 0, 255)
    assert [panel.sliders[key].value() for key in "rgb"] == [0, 255, 0]

    panel.sliders["b"].setValue(255)
    assert panel.sliders["h"].value() == 180  # cyan, derived from the RGB move


def test_hue_survives_a_trip_through_grey(panel):
    """A colour with zero saturation has no hue to recover, so a hue slider
    recomputed from the pixels would snap to red the moment someone dragged
    saturation down and back up, with the colour coming back wrong."""
    panel.set_primary((0, 0, 255, 255))
    panel.sliders["s"].setValue(0)
    assert panel.sliders["h"].value() == 240
    panel.sliders["s"].setValue(100)
    assert panel.primary_color == (0, 0, 255, 255)


def test_value_zero_keeps_the_hue_too(panel):
    panel.set_primary((0, 255, 0, 255))
    panel.sliders["v"].setValue(0)
    assert panel.primary_color[:3] == (0, 0, 0)
    panel.sliders["v"].setValue(100)
    assert panel.primary_color == (0, 255, 0, 255)


def test_a_grey_typed_as_hex_keeps_the_hue_slider_where_it_was(panel):
    """A grey arriving as RGB has no hue of its own, so the slider stays put
    rather than snapping to red; saturation is remembered as 0.

    Revert: drop the zero-saturation branch from `TrackedColour.set_rgba`.
    """
    panel.set_primary((0, 0, 255, 255))
    panel.hex_edit.setText("808080")
    panel.hex_edit.editingFinished.emit()
    assert panel.primary_color == (128, 128, 128, 255)
    assert [panel.sliders[key].value() for key in "hs"] == [240, 0]


def test_leaving_the_hex_box_unchanged_keeps_an_exact_hsv(panel):
    """Rounded RGB cannot give back a low-saturation hue, so finishing an
    edit that changed nothing must not re-derive HSV from the hex value.

    Revert: drop the unchanged-value early return from `_on_hex_edited`.
    """
    panel.active_tracked.set_rgba_hsv((*hsv_to_rgb(37, 3, 100), 255), (37, 3, 100))
    panel.announce_active()
    assert rgb_to_hsv(panel.primary_color)[0] != 37  # what recomputing says
    panel.hex_edit.setFocus()
    panel.hex_edit.editingFinished.emit()
    assert panel.active_hsv == (37, 3, 100)


def test_a_tracked_grey_keeps_its_hue():
    colour = TrackedColour((0, 0, 255, 255))
    colour.set_rgba((90, 90, 90, 255))
    assert colour.hsv == (240, 0, 90)
    colour.set_rgba((0, 0, 0, 255))
    assert colour.hsv == (240, 0, 0)


def test_a_tracked_rgb_channel_move_recomputes_hsv():
    colour = TrackedColour((255, 0, 0, 255))
    colour.set_rgb_channel(2, 255)
    assert colour.rgba == (255, 0, 255, 255)
    assert colour.hsv == (300, 255, 255)


def test_a_tracked_hsv_move_keeps_hue_and_saturation_exactly():
    """Rounded RGB cannot give back a low-saturation hue, so an HSV edit keeps
    what it was given rather than re-deriving it."""
    colour = TrackedColour((100, 100, 100, 200))
    colour.set_hsv_component(0, 37)
    colour.set_hsv_component(1, 3)
    assert colour.hsv == (37, 3, 100)
    assert colour.rgba == (*hsv_to_rgb(37, 3, 100), 200)
    assert rgb_to_hsv(colour.rgba)[0] != 37  # what recomputing would have said


def test_a_tracked_alpha_move_touches_neither_triple():
    colour = TrackedColour((10, 20, 30, 255), hsv=(77, 5, 30))
    colour.set_alpha(9)
    assert colour.rgba == (10, 20, 30, 9)
    assert colour.hsv == (77, 5, 30)


def test_each_slider_has_a_numeric_readout(panel):
    panel.set_primary((12, 0, 0, 255))
    assert panel.slider_values["r"].text() == "12"
    panel.sliders["r"].setValue(200)
    assert panel.slider_values["r"].text() == "200"


def test_numeric_selectors_use_the_shared_spin_box_and_channel_ranges(panel):
    from daubed.ui.option_fields import OptionSpinBox

    for key, _label, maximum, tip in SLIDER_ROWS:
        field = panel.slider_values[key]
        assert isinstance(field, OptionSpinBox), key
        assert (field.minimum(), field.maximum()) == (0, maximum)
        assert not field.keyboardTracking()
        assert field.accessibleName() == tip.rstrip(".")


@pytest.mark.parametrize("slot", [0, 1])
@pytest.mark.parametrize("source", ["sliders", "slider_values"])
@pytest.mark.parametrize(
    ("key", "amount", "expected"),
    [
        ("r", 123, (123, 0, 0, 200)),
        ("g", 45, (255, 45, 0, 200)),
        ("b", 67, (255, 0, 67, 200)),
        ("h", 37, (*hsv_to_rgb(37, 255, 255), 200)),
        ("s", 1, (255, 252, 252, 200)),
        ("v", 39, (99, 0, 0, 200)),
        ("a", 42, (255, 0, 0, 42)),
    ],
)
def test_numeric_and_slider_edits_sync_once_in_only_the_active_slot(
    live_panel, slot, source, key, amount, expected
):
    """Control: disconnect the numeric edit path or stop refreshing its value."""
    panel = live_panel
    panel.set_primary((255, 0, 0, 200))
    panel.set_secondary((255, 0, 0, 200))
    panel.set_active_slot(slot)
    primary, secondary, document = [], [], []
    panel.primary_changed.connect(primary.append)
    panel.secondary_changed.connect(secondary.append)
    panel.document_changed.connect(lambda: document.append(True))

    getattr(panel, source)[key].setValue(amount)

    assert panel.sliders[key].value() == panel.slider_values[key].value() == amount
    assert (primary, secondary) == (([expected], []) if slot == 0 else ([], [expected]))
    assert (panel.primary_color, panel.secondary_color)[slot] == expected
    assert (panel.primary_color, panel.secondary_color)[1 - slot] == (255, 0, 0, 200)
    assert panel.hex_edit.text() == "{:02X}{:02X}{:02X}{:02X}".format(*expected)
    assert not panel.document.history.undo_items()
    assert document == []


def test_numeric_refresh_preserves_rgb_precision_and_emits_no_field_edits(live_panel):
    """Control: replace the numeric refresh's blocked show_value with setValue."""
    panel = live_panel
    fields, sliders, primary = [], [], []
    for field in panel.slider_values.values():
        field.valueChanged.connect(fields.append)
    for slider in panel.sliders.values():
        slider.valueChanged.connect(sliders.append)
    panel.primary_changed.connect(primary.append)

    panel.set_primary((11, 88, 137, 59))

    assert panel.primary_color == (11, 88, 137, 59)
    assert [panel.slider_values[key].value() for key in "rgbhsva"] == [
        11,
        88,
        137,
        203,
        92,
        54,
        59,
    ]
    assert fields == sliders == []
    assert primary == [(11, 88, 137, 59)]


def test_numeric_hsv_edits_keep_exact_hue_through_grey_and_alpha(live_panel):
    panel = live_panel
    panel.active_tracked.set_rgba_hsv((*hsv_to_rgb(37, 3, 100), 200), (37, 3, 100))
    panel.announce_active()
    panel.slider_values["h"].setValue(41)
    assert panel.active_hsv == (41, 3, 100)
    panel.slider_values["s"].setValue(0)
    assert panel.primary_color == (100, 100, 100, 200)
    assert panel.slider_values["h"].value() == 41
    panel.slider_values["a"].setValue(17)
    assert panel.active_hsv == (41, 0, 100)
    panel.slider_values["s"].setValue(1)
    assert panel.active_hsv == (41, 3, 100)
    assert panel.primary_color == (*hsv_to_rgb(41, 3, 100), 17)


def test_numeric_fields_follow_slots_swap_reset_and_document_changes(live_panel):
    panel = live_panel
    panel.set_primary((10, 20, 30, 40))
    panel.set_secondary((50, 60, 70, 80))
    panel.set_active_slot(1)
    assert [panel.slider_values[key].value() for key in "rgba"] == [50, 60, 70, 80]
    panel.swap()
    assert [panel.slider_values[key].value() for key in "rgba"] == [10, 20, 30, 40]
    panel.set_document(_indexed())
    panel.set_document(_rgba())
    assert [panel.slider_values[key].value() for key in "rgba"] == [10, 20, 30, 40]
    panel.reset_to_defaults()
    assert [panel.slider_values[key].value() for key in "rgba"] == [255, 255, 255, 255]


@pytest.mark.parametrize("document", [None, _indexed])
def test_numeric_fields_and_sliders_explain_disabled_state_and_restore_tips(
    live_panel, document
):
    """Control: omit the per-channel tooltip/status-tip refresh."""
    panel = live_panel
    panel.set_document(document() if document else None)
    for key, *_ in SLIDER_ROWS:
        for widget in (panel.sliders[key], panel.slider_values[key]):
            assert not widget.isEnabled()
            assert widget.toolTip() == widget.statusTip() == panel.note.text()
    panel.set_document(_rgba())
    for key, _label, _maximum, tip in SLIDER_ROWS:
        for widget in (panel.sliders[key], panel.slider_values[key]):
            assert widget.isEnabled()
            assert widget.toolTip() == widget.statusTip() == tip


def test_each_swatch_keeps_its_own_tip_across_documents(live_panel):
    """The secondary swatch once took the primary's tip on every document change."""
    panel = live_panel
    for document in (None, _rgba()):
        panel.set_document(document)
        assert panel.primary.toolTip() == SWATCH_TIPS[0]
        assert panel.secondary.toolTip() == SWATCH_TIPS[1]


@pytest.mark.parametrize(
    ("key", "modifiers"),
    [(Qt.Key_Return, Qt.NoModifier), (Qt.Key_Enter, Qt.KeypadModifier)],
)
def test_numeric_entry_commits_once_without_running_the_canvas_command(
    window, qapp, key, modifiers
):
    """Control: use QSpinBox instead of the Return-claiming OptionSpinBox."""
    from PyQt5.QtCore import QEvent
    from PyQt5.QtGui import QKeyEvent
    from PyQt5.QtTest import QTest
    from PyQt5.QtWidgets import QApplication

    window.new_file(Size(4, 4))
    window.select_all()
    selection = window.document.selection
    steps = len(window.document.history.undo_items())
    panel = window.colours_panel
    field = panel.slider_values["r"]
    seen = []
    panel.primary_changed.connect(seen.append)
    window.show()
    QApplication.setActiveWindow(window)
    field.setFocus(Qt.OtherFocusReason)
    qapp.processEvents()
    field.selectAll()
    QTest.keyClicks(field, "123")
    assert seen == []
    assert panel.primary_color == DEFAULT_PRIMARY

    override = QKeyEvent(QEvent.ShortcutOverride, key, modifiers)
    override.ignore()
    QApplication.sendEvent(field, override)
    assert override.isAccepted()
    QTest.keyClick(field, key, modifiers)

    assert seen == [(123, 0, 0, 255)]
    assert panel.sliders["r"].value() == field.value() == 123
    assert window.document.selection == selection
    assert len(window.document.history.undo_items()) == steps
    window.canvas.setFocus(Qt.OtherFocusReason)
    QTest.keyClick(window.canvas, Qt.Key_Return)
    assert window.document.selection is None


def test_the_gradient_sliders_carry_a_groove_gradient(live_panel):
    """The R/G/B/H/S/V sliders get a colour-bar groove; Alpha keeps a plain
    one, since a meaningful alpha gradient needs a checkerboard backdrop this
    slider does not have."""
    live_panel.set_primary((10, 20, 30, 255))
    for key in ("r", "g", "b", "h", "s", "v"):
        assert "qlineargradient" in live_panel.sliders[key].styleSheet()
    assert "qlineargradient" not in live_panel.sliders["a"].styleSheet()


def test_the_rgb_gradient_bars_are_fixed(live_panel):
    """Not dependent on the colour being edited: a bar that changed shape
    with every other slider would have to be re-read each time, where a bar
    that always looks the same only ever needs reading once."""
    live_panel.set_primary((10, 20, 30, 255))
    before = {key: live_panel.sliders[key].styleSheet() for key in "rgb"}
    live_panel.set_primary((250, 5, 200, 40))
    after = {key: live_panel.sliders[key].styleSheet() for key in "rgb"}
    assert before == after
    assert "rgb(0, 0, 0)" in after["r"]
    assert "rgb(255, 0, 0)" in after["r"]
    assert "rgb(0, 0, 0)" in after["g"]
    assert "rgb(0, 255, 0)" in after["g"]
    assert "rgb(0, 0, 0)" in after["b"]
    assert "rgb(0, 0, 255)" in after["b"]


def test_the_hue_bar_is_a_fixed_full_spectrum(live_panel):
    live_panel.set_primary((10, 20, 30, 255))
    before = live_panel.sliders["h"].styleSheet()
    live_panel.set_primary((250, 5, 200, 40))
    assert live_panel.sliders["h"].styleSheet() == before
    assert "rgb(255, 0, 0)" in before


def test_the_saturation_and_value_bars_track_only_the_hue(live_panel):
    live_panel.set_primary((0, 255, 0, 255))  # pure green, hue 120
    s_css = live_panel.sliders["s"].styleSheet()
    v_css = live_panel.sliders["v"].styleSheet()
    assert "rgb(255, 255, 255)" in s_css
    assert "rgb(0, 255, 0)" in s_css
    assert "rgb(0, 0, 0)" in v_css
    assert "rgb(0, 255, 0)" in v_css

    # Dimming the value must not change either bar: both follow hue alone.
    live_panel.sliders["v"].setValue(50)
    assert live_panel.sliders["s"].styleSheet() == s_css
    assert live_panel.sliders["v"].styleSheet() == v_css


def _colourfulness(image) -> float:
    total = 0
    for y in range(image.height()):
        for x in range(image.width()):
            pixel = image.pixelColor(x, y)
            channels = (pixel.red(), pixel.green(), pixel.blue())
            total += max(channels) - min(channels)
    return total / (image.width() * image.height())


@pytest.mark.parametrize("theme", themes.NAMES[1:])
def test_a_disabled_gradient_slider_loses_its_colour(panel, qapp, theme):
    """A stylesheet groove bypasses the disabled-slider dimming, so with the
    sheet kept an indexed document rendered all six bars pixel-identical to
    enabled. `apply_theme` because it is the dimming proxy's only install site."""
    from daubed.ui.theme import apply_theme

    apply_theme(qapp, theme)
    panel.resize(300, 400)
    panel.show()
    panel.set_primary((10, 200, 30, 255))
    panel.set_document(_rgba())
    qapp.processEvents()
    enabled = {key: panel.sliders[key].grab().toImage() for key in GRADIENT_KEYS}
    # A tinted theme's chrome is not slider colour.
    window = qapp.palette().color(QPalette.Window)
    chrome = max(window.getRgb()[:3]) - min(window.getRgb()[:3])

    panel.set_document(_indexed())
    qapp.processEvents()
    for key in GRADIENT_KEYS:
        disabled = panel.sliders[key].grab().toImage()
        assert disabled != enabled[key], key
        colour_left = _colourfulness(disabled) - chrome
        assert colour_left < 0.2 * (_colourfulness(enabled[key]) - chrome), key

    panel.set_document(_rgba())
    qapp.processEvents()
    for key in GRADIENT_KEYS:
        assert panel.sliders[key].grab().toImage() == enabled[key], key


def test_hex_input_defaults_untyped_digits_to_the_default_tail():
    """Empty is opaque black, a partial value defaults the rest from
    `HEX_DEFAULT_TAIL`, and a plain 6-digit RRGGBB (the common case, since
    most people typing a hex colour do not think in alpha) comes in fully
    opaque rather than fully invisible."""
    assert parse_hex_input("") == (0, 0, 0, 255)
    assert parse_hex_input("FF") == (255, 0, 0, 255)
    assert parse_hex_input("336699") == (51, 102, 153, 255)
    assert parse_hex_input("336699FF") == (51, 102, 153, 255)
    assert parse_hex_input("33669980") == (51, 102, 153, 0x80)


def test_hex_input_strips_non_hex_characters_and_is_case_insensitive():
    assert parse_hex_input("#ff0000") == (255, 0, 0, 255)
    assert parse_hex_input("  aB  ") == (0xAB, 0, 0, 255)


def test_hex_input_ignores_anything_past_eight_digits():
    assert parse_hex_input("336699FF0000") == (51, 102, 153, 255)


def test_default_hex_tail_is_opaque_black():
    """The one fact `parse_hex_input`'s behaviour rests on, pinned so a
    change to the constant cannot silently change what "untyped" means
    without a test noticing."""
    assert HEX_DEFAULT_TAIL == "000000FF"


def test_editing_the_hex_box_sets_the_active_colour(panel):
    panel.set_primary((1, 2, 3, 4))
    panel.hex_edit.setText("336699")
    panel.hex_edit.editingFinished.emit()
    assert panel.primary_color == (0x33, 0x66, 0x99, 255)


def test_editing_the_hex_box_sets_whichever_slot_is_active(panel):
    panel.set_active_slot(1)
    panel.hex_edit.setText("AABBCC")
    panel.hex_edit.editingFinished.emit()
    assert panel.secondary_color == (0xAA, 0xBB, 0xCC, 255)
    assert panel.primary_color == DEFAULT_PRIMARY


def test_the_hex_box_shows_the_active_colour_padded_and_uppercase(panel):
    panel.set_primary((0xAB, 0xCD, 0xEF, 0x12))
    assert panel.hex_edit.text() == "ABCDEF12"


def test_the_hex_box_follows_a_swap(panel):
    panel.set_primary((10, 20, 30, 255))
    panel.set_secondary((200, 100, 50, 255))
    panel.swap()
    assert panel.hex_edit.text() == "C86432FF"


def test_the_sliders_follow_a_swap(panel):
    panel.set_primary((10, 20, 30, 255))
    panel.set_secondary((200, 100, 50, 255))
    panel.swap()
    assert [panel.sliders[key].value() for key in "rgb"] == [200, 100, 50]


def test_hue_saturation_and_value_follow_a_swap(panel):
    """A swap exchanges the two tracked colours whole. Reversing only the RGB
    pair left H/S/V showing the other slot's remembered values, which for a
    grey (whose hue only memory holds) cannot be recomputed either.

    Revert: make `swap` exchange only the two slots' RGBA.
    """
    panel.set_primary((0, 0, 255, 255))
    panel.sliders["s"].setValue(0)  # a grey that remembers hue 240
    panel.set_secondary((0, 255, 0, 255))
    panel.swap()
    assert [panel.sliders[key].value() for key in "hsv"] == [120, 100, 100]
    panel.swap()
    assert [panel.sliders[key].value() for key in "hsv"] == [240, 0, 100]


def test_the_conversions_agree_at_the_primaries():
    """Pinned exactly, because a hue scaled by 359 instead of 360 gives 30, 200,
    31 for pure green and looks almost right."""
    assert rgb_to_hsv((255, 0, 0, 255)) == (0, 255, 255)
    assert rgb_to_hsv((0, 255, 0, 255)) == (120, 255, 255)
    assert rgb_to_hsv((0, 0, 255, 255)) == (240, 255, 255)
    assert hsv_to_rgb(120, 255, 255) == (0, 255, 0)
    assert hsv_to_rgb(360, 255, 255) == hsv_to_rgb(0, 255, 255)
