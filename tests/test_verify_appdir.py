"""`tools/verify_appdir.py`'s checks that the AppImage's documentation copy
of the third-party licence texts matches the bundled onedir's, and that the
onedir covers its host libraries."""

from __future__ import annotations

from tools.host_licences import MANIFEST_NAME, PYTHON_LICENCE_NAME
from tools.qt_notices import BUNDLED_SUPPLEMENT
from tools.verify_appdir import host_errors, qt_errors, third_party_errors


def _fill(directory, names):
    directory.mkdir(parents=True)
    for name in names:
        (directory / name).write_text(name)


def test_matching_copies_pass(tmp_path):
    _fill(tmp_path / "bundled", ["a-LICENSE", "b-COPYING"])
    _fill(tmp_path / "doc", ["a-LICENSE", "b-COPYING"])
    assert third_party_errors(tmp_path / "bundled", tmp_path / "doc") == []


def test_a_file_short_is_named(tmp_path):
    _fill(tmp_path / "bundled", ["a-LICENSE", "b-COPYING"])
    _fill(tmp_path / "doc", ["a-LICENSE"])
    (error,) = third_party_errors(tmp_path / "bundled", tmp_path / "doc")
    assert error.endswith("lacks b-COPYING")


def test_an_extra_or_altered_file_is_named(tmp_path):
    _fill(tmp_path / "bundled", ["a-LICENSE", "b-COPYING"])
    _fill(tmp_path / "doc", ["a-LICENSE", "b-COPYING", "c-stray"])
    (tmp_path / "doc" / "a-LICENSE").write_text("truncated")
    errors = third_party_errors(tmp_path / "bundled", tmp_path / "doc")
    assert len(errors) == 2
    assert errors[0].endswith("has c-stray, which the bundle does not")
    assert errors[1].endswith("a-LICENSE differs from the bundle's copy")


def test_an_onedir_without_host_licence_texts_fails(tmp_path):
    # An AppDir staged from an onedir built before host texts were collected.
    site = tmp_path / "site-packages"
    site.mkdir()
    contents = tmp_path / "AppDir" / "usr" / "bin" / "daubED" / "_internal"
    _fill(contents / "third-party", ["a-LICENSE", PYTHON_LICENCE_NAME])
    (contents / "libhost.so.1").write_bytes(b"\x7fELF")
    (error,) = host_errors(contents, site)
    assert error.endswith(f"lacks {MANIFEST_NAME}")

    (contents / "third-party" / MANIFEST_NAME).write_text("libhost.so.1\tpkg\ta-LICENSE\n")
    assert host_errors(contents, site) == []


def test_an_onedir_qt_binary_outside_the_notices_fails(tmp_path):
    contents = tmp_path / "AppDir" / "usr" / "bin" / "daubED" / "_internal"
    _fill(contents / "PyQt5" / "Qt5" / "lib", ["libQt5Core.so.5"])
    _fill(contents / "PyQt5" / "Qt5" / "plugins" / "platforms", ["libqwebgl.so"])
    errors = qt_errors(contents)
    assert errors[0].endswith(f"lacks {BUNDLED_SUPPLEMENT}")
    assert len(errors) == 3

    _fill(contents / "third-party", [])
    (contents / "third-party" / BUNDLED_SUPPLEMENT).write_text(
        "Repositories: qtbase, qtwebglplugin\n"
    )
    assert qt_errors(contents) == []
    _fill(contents / "PyQt5" / "Qt5" / "plugins" / "sqldrivers", ["libqsqlite.so"])
    (error,) = qt_errors(contents)
    assert "plugins/sqldrivers/libqsqlite.so is bundled" in error


def test_an_empty_or_absent_bundle_copy_fails(tmp_path):
    _fill(tmp_path / "bundled", [])
    _fill(tmp_path / "doc", [])
    assert third_party_errors(tmp_path / "bundled", tmp_path / "doc")
    assert third_party_errors(tmp_path / "absent", tmp_path / "doc")
