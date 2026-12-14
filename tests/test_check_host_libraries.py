"""`tools/check_host_libraries.py`: a bundle's host libraries against the
checked-in list. The licence checks cannot see a library that is simply
absent, which is the failure a build host with a short package list makes."""

from __future__ import annotations

import pytest

from tools import check_host_libraries as chl
from tools.host_licences import MANIFEST_NAME

EXPECTED = """\
# A comment, then a blank line, are both skipped.

libffi.so.8\tlibffi8
libssl.so.3\tlibssl3
libcrypto.so.3\tlibssl3
python3.11/lib-dynload/_ssl.cpython-311-x86_64-linux-gnu.so\tlibpython3.11-stdlib
"""


def _manifest(expected: str = EXPECTED) -> str:
    """A bundle manifest carrying exactly `expected`'s libraries."""
    rows = [line for line in expected.splitlines() if line.strip() and not line.startswith("#")]
    return "# header\n" + "".join(
        f"{row}\tdebian-{row.split(chr(9))[1]}-copyright,common-licenses-GPL\n" for row in rows
    )


def _differences(manifest: str) -> list[str]:
    return chl.differences(chl.parse_expected(EXPECTED), chl.bundled(manifest))


def test_a_bundle_carrying_exactly_the_expected_libraries_passes():
    assert _differences(_manifest()) == []


def test_a_library_the_bundle_lacks_is_named():
    manifest = _manifest().replace("libffi.so.8\tlibffi8\t", "#libffi.so.8\tlibffi8\t")
    assert _differences(manifest) == [
        "MISSING  libffi.so.8 (libffi8): expected, not in this bundle"
    ]


def test_a_library_nobody_expected_is_named():
    manifest = _manifest() + "libzstd.so.1\tlibzstd1\tdebian-libzstd1-copyright\n"
    assert _differences(manifest) == [
        "EXTRA  libzstd.so.1 (libzstd1): in this bundle, not expected"
    ]


def test_a_library_from_another_package_is_named():
    manifest = _manifest().replace("libssl.so.3\tlibssl3\t", "libssl.so.3\tlibssl3t64\t")
    assert _differences(manifest) == [
        "MOVED  libssl.so.3: expected from libssl3, this bundle's is from libssl3t64"
    ]


def test_every_difference_is_reported_not_only_the_first():
    manifest = _manifest().replace("libffi.so.8\tlibffi8\t", "libffi.so.9\tlibffi9\t")
    assert [line.split()[0] for line in _differences(manifest)] == ["MISSING", "EXTRA"]


def test_each_package_is_listed_once_for_the_installer():
    assert chl.packages(chl.parse_expected(EXPECTED)) == [
        "libffi8",
        "libpython3.11-stdlib",
        "libssl3",
    ]


def test_an_updated_list_reads_back_as_the_bundle_it_was_made_from():
    found = chl.bundled(_manifest())
    assert chl.parse_expected(chl.render_expected(found)) == found


@pytest.mark.parametrize(
    "text, complaint",
    [
        ("libffi.so.8\n", "line 1 is not two tab-separated fields"),
        ("libffi.so.8\tlibffi8\textra\n", "line 1 is not two tab-separated fields"),
        ("libffi.so.8\t\n", "line 1 is not two tab-separated fields"),
        ("libffi.so.8\tlibffi8\nlibffi.so.8\tlibffi8\n", "line 2 repeats libffi.so.8"),
    ],
)
def test_a_malformed_expected_list_is_refused(text, complaint):
    with pytest.raises(chl.ExpectedError, match=complaint):
        chl.parse_expected(text)


def test_the_command_compares_lists_packages_and_updates(tmp_path, monkeypatch, capsys):
    expected = tmp_path / "host-libraries.expected"
    expected.write_text(EXPECTED, encoding="utf-8")
    monkeypatch.setattr(chl, "EXPECTED", expected)
    release = tmp_path / "debian_version"
    release.write_text("12.15\n", encoding="utf-8")
    monkeypatch.setattr(chl, "DEBIAN_VERSION", release)
    manifest = tmp_path / MANIFEST_NAME
    manifest.write_text(_manifest(), encoding="utf-8")

    assert chl.main([str(manifest)]) == 0
    assert "PASSED, 4 libraries from 3 packages" in capsys.readouterr().out

    assert chl.main(["--packages"]) == 0
    assert capsys.readouterr().out.split() == ["libffi8", "libpython3.11-stdlib", "libssl3"]

    manifest.write_text(_manifest() + "libzstd.so.1\tlibzstd1\ttext\n", encoding="utf-8")
    assert chl.main([str(manifest)]) == 1
    output = capsys.readouterr().out
    assert "EXTRA  libzstd.so.1" in output and "FAILED, 1 differences" in output

    assert chl.main([str(manifest), "--update"]) == 0
    capsys.readouterr()
    assert chl.main([str(manifest)]) == 0
    assert "libzstd.so.1\tlibzstd1\n" in expected.read_text(encoding="utf-8")

    assert chl.main([str(tmp_path / "absent.txt")]) == 1
    assert "no manifest at" in capsys.readouterr().err


@pytest.mark.parametrize("release", ["13.2\n", "trixie/sid\n", None])
def test_the_list_is_not_rewritten_on_a_system_that_is_not_debian_12(
    release, tmp_path, monkeypatch, capsys
):
    """Another system's package names in the list would send the container
    build after packages Debian 12 does not have."""
    expected = tmp_path / "host-libraries.expected"
    expected.write_text(EXPECTED, encoding="utf-8")
    monkeypatch.setattr(chl, "EXPECTED", expected)
    version_file = tmp_path / "debian_version"
    if release is not None:
        version_file.write_text(release, encoding="utf-8")
    monkeypatch.setattr(chl, "DEBIAN_VERSION", version_file)
    manifest = tmp_path / MANIFEST_NAME
    manifest.write_text(_manifest() + "libzstd.so.1\tlibzstd1\ttext\n", encoding="utf-8")

    assert chl.main([str(manifest), "--update"]) == 1
    assert "not Debian 12" in capsys.readouterr().err
    assert expected.read_text(encoding="utf-8") == EXPECTED


def test_the_checked_in_list_parses_and_names_the_interpreter():
    """The live file feeds the container's package install, so a line a hand
    edit broke would surface there, minutes into a hosted build."""
    expected = chl.parse_expected(chl.EXPECTED.read_text(encoding="utf-8"))
    assert any(path.startswith("libpython3.") for path in expected)
    assert all(" " not in package for package in chl.packages(expected))
