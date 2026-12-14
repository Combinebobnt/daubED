"""What the suite needs from the machine it runs on, checked by name.

When one of these is missing, a great many unrelated tests fail at once with
numbers that say nothing about the cause; the test here fails with the cause.
"""

from __future__ import annotations

import sys
from pathlib import Path

TESTS = Path(__file__).resolve().parent


def test_qt_resolves_a_real_font(qapp):
    """Every layout cap in the suite is measured against a real font. With
    none, Qt hands back an empty family at -1px, text measures as nothing, and
    nearly two hundred layout tests fail with no hint why."""
    from PyQt5.QtGui import QFontDatabase, QFontInfo

    remedy = (
        "point QT_QPA_FONTDIR at a folder of .ttf files (the offscreen platform "
        "on Windows reads fonts from nowhere else)"
        if sys.platform == "win32"
        else "install a system font, such as the fonts-dejavu-core package"
    )
    for label, font in (
        ("application", qapp.font()),
        ("general", QFontDatabase.systemFont(QFontDatabase.GeneralFont)),
    ):
        info = QFontInfo(font)
        assert info.family() and info.pixelSize() > 0, (
            f"Qt resolved no real {label} font ({info.family()!r} at "
            f"{info.pixelSize()}px): {remedy}"
        )


def test_the_message_box_tests_carry_the_marker_windows_deselects_by():
    """The deselection is by marker name, so a renamed marker would let the
    crashing tests back into a Windows run. Read statically: a run of one file
    must not fail this."""
    from tests.conftest import REAL_MESSAGE_BOX

    source = (TESTS / "test_prompts.py").read_text(encoding="utf-8")
    assert f"pytest.mark.{REAL_MESSAGE_BOX}" in source
    assert "@SHOWS_A_BOX" in source


def test_marked_items_are_deselected_only_where_message_boxes_crash(monkeypatch):
    from tests import conftest

    class Item:
        def __init__(self, marked):
            self.marked = marked

        def get_closest_marker(self, name):
            return object() if self.marked and name == conftest.REAL_MESSAGE_BOX else None

    class Hook:
        def __init__(self):
            self.deselected = []

        def pytest_deselected(self, items):
            self.deselected += items

    class Config:
        hook = Hook()

    marked, plain = Item(True), Item(False)
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    for platform, expected in (("linux", [marked, plain]), ("win32", [plain])):
        monkeypatch.setattr(sys, "platform", platform)
        items = [marked, plain]
        conftest.pytest_collection_modifyitems(Config, items)
        assert items == expected, platform
    assert Config.hook.deselected == [marked]


def test_the_native_windows_platform_keeps_the_message_box_tests(monkeypatch):
    from tests import conftest

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setenv("QT_QPA_PLATFORM", "windows")
    assert not conftest.message_boxes_crash_here()
