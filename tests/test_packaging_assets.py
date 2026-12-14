"""The packaging assets that ship in the repository: the application icon and
the desktop entry.

**Properties, never byte-identity against `tools/gen_app_icon.py`'s output.**
Check what the launcher needs, without pinning the artwork or PNG encoding.

Default tier: nothing below builds anything or needs a build to exist.
"""

from __future__ import annotations

import configparser
from pathlib import Path

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
ICON_PATH = ROOT / "daubed" / "app_icon.png"
DESKTOP_PATH = ROOT / "packaging" / "daubED.desktop"

#: What a launcher needs before it will show an entry at all. `Exec` and
#: `Icon` are the two that fail quietly rather than loudly: a wrong `Exec`
#: gives a menu item that does nothing, a wrong `Icon` a blank tile.
REQUIRED_DESKTOP_KEYS = ("Type", "Name", "Exec", "Icon", "Categories")


@pytest.fixture(scope="module")
def desktop_entry():
    parser = configparser.ConfigParser(strict=False, interpolation=None)
    parser.read(DESKTOP_PATH)
    assert "Desktop Entry" in parser
    return parser["Desktop Entry"]


def test_the_icon_is_a_256_square_rgba_png():
    with Image.open(ICON_PATH) as image:
        image.load()
        assert image.format == "PNG"
        assert image.mode == "RGBA"
        assert image.size == (256, 256)


def test_the_rounded_backplate_leaves_transparent_corners():
    with Image.open(ICON_PATH) as image:
        alpha = image.getchannel("A")
        for x in (0, image.width - 8):
            for y in (0, image.height - 8):
                assert alpha.crop((x, y, x + 8, y + 8)).getextrema() == (0, 0)


def test_the_icon_is_reachable_the_way_the_program_reaches_it():
    """The program resolves it through `importlib.resources`, not through a
    `__file__` walk, so that one path works in a source tree and inside a
    frozen bundle alike. Pinned here because a file that exists at the
    repository path and not at the resource path is exactly the shape of a
    packaging bug that shows up only in the built artifact."""
    from daubed.app import app_icon_path

    assert app_icon_path().is_file()
    assert app_icon_path().read_bytes() == ICON_PATH.read_bytes()


def test_the_desktop_entry_carries_every_required_key(desktop_entry):
    for key in REQUIRED_DESKTOP_KEYS:
        assert desktop_entry.get(key, "").strip(), f"missing key {key!r}"
    assert desktop_entry["Type"] == "Application"
    assert desktop_entry["Categories"].endswith(";")


def test_the_desktop_entry_passes_a_file_argument(desktop_entry):
    """`%f` is only honest because `app.main()` opens a bare path argument.
    An `Exec` with `%f` on a binary that ignored argv would make "Open With
    daubED" launch an empty editor, which reads as a broken association."""
    assert desktop_entry["Exec"] == "daubED %f"


def test_the_desktop_entry_matches_the_running_window(desktop_entry):
    """`StartupWMClass` is how a running window is associated back to its
    launcher entry; a mismatch shows as a second, unnamed taskbar item."""
    assert desktop_entry["StartupWMClass"] == "daubED"
    # Matches the basename the build script installs into hicolor/, with no
    # extension, which is what the icon theme spec looks up.
    assert desktop_entry["Icon"] == "daubED"
