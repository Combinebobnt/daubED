"""The Qt-free half of the icon vocabulary: the closed name list, and the
header-only check an addon's own icon file has to pass.

`daubed.core.icon_names` exists so the operation registry can validate an icon
without Qt, so only the re-export check below imports the Qt side at all.
"""

import pytest

from daubed.core.icon_names import (
    ADDON_ICON_MAX_BYTES,
    ADDON_ICON_PREFIX,
    ICON_NAMES,
    check_addon_icon_file,
)


def test_the_ui_module_re_exports_the_same_vocabulary():
    """Every existing call site asks `ui.icons` for the list; the move must
    not leave two lists that can drift apart."""
    from daubed.ui import icons

    assert icons.ICON_NAMES is ICON_NAMES


def test_the_vocabulary_has_no_duplicates_and_no_addon_names():
    assert len(set(ICON_NAMES)) == len(ICON_NAMES)
    assert not any(name.startswith(ADDON_ICON_PREFIX) for name in ICON_NAMES)


def test_a_small_png_is_accepted(write_png_icon):
    check_addon_icon_file(write_png_icon())
    check_addon_icon_file(str(write_png_icon("as_string.png")))


@pytest.mark.parametrize("width, height", [(1, 1), (256, 256), (256, 1)])
def test_the_size_limits_are_inclusive(write_png_icon, width, height):
    check_addon_icon_file(write_png_icon(width=width, height=height, header_only=True))


def test_a_relative_path_is_refused(write_png_icon, monkeypatch):
    path = write_png_icon()
    monkeypatch.chdir(path.parent)
    with pytest.raises(ValueError, match="absolute"):
        check_addon_icon_file(path.name)


def test_an_empty_path_is_refused():
    with pytest.raises(ValueError, match="absolute"):
        check_addon_icon_file("")


def test_a_missing_file_is_refused(tmp_path):
    with pytest.raises(ValueError, match="does not exist"):
        check_addon_icon_file(tmp_path / "absent.png")


def test_a_directory_is_refused(tmp_path):
    with pytest.raises(ValueError, match="not a file"):
        check_addon_icon_file(tmp_path)


def test_a_file_that_is_not_a_png_is_refused(tmp_path):
    path = tmp_path / "icon.png"
    path.write_bytes(b"\xff\xd8\xff\xe0" + b"\x00" * 60)
    with pytest.raises(ValueError, match="not a PNG"):
        check_addon_icon_file(path)


def test_a_file_shorter_than_the_header_is_refused(write_png_icon):
    path = write_png_icon(header_only=True)
    path.write_bytes(path.read_bytes()[:20])
    with pytest.raises(ValueError, match="not a PNG"):
        check_addon_icon_file(path)


@pytest.mark.parametrize(
    "width, height", [(100000, 100000), (257, 16), (16, 257), (0, 16), (16, 0)]
)
def test_a_png_declaring_an_out_of_range_size_is_refused(write_png_icon, width, height):
    """Built as a 24-byte header, never a real image: the file claims the size
    and the check must refuse it from that claim alone."""
    path = write_png_icon(width=width, height=height, header_only=True)
    with pytest.raises(ValueError, match=f"{width}x{height}"):
        check_addon_icon_file(path)


def test_a_file_over_the_byte_limit_is_refused_before_it_is_read(write_png_icon):
    """A valid 16x16 header padded past the limit, so only the byte count can
    refuse it. The padding is a sparse `truncate`, which allocates nothing."""
    path = write_png_icon(header_only=True)
    with open(path, "r+b") as handle:
        handle.truncate(ADDON_ICON_MAX_BYTES + 1)
    with pytest.raises(ValueError, match="byte limit"):
        check_addon_icon_file(path)


def test_a_file_exactly_at_the_byte_limit_is_accepted(write_png_icon):
    path = write_png_icon(header_only=True)
    with open(path, "r+b") as handle:
        handle.truncate(ADDON_ICON_MAX_BYTES)
    check_addon_icon_file(path)
