"""`tools/host_runtime.py`: the libraries a frozen build leaves to the target
system, filtered out of the spec's TOC and checked absent from the bundle."""

from __future__ import annotations

import sys

import pytest

import tools.verify_frozen_build as vfb
from tools.host_runtime import HOST_PROVIDED, bundled_host_provided, without_host_provided
from tools.verify_appdir import host_runtime_errors


def test_the_filter_drops_each_host_library_by_file_name_and_keeps_the_rest():
    kept = [
        ("libpython3.11.so.1.0", "/usr/lib/x86_64-linux-gnu/libpython3.11.so.1.0", "BINARY"),
        # An exact-name match, not a prefix one: a near-miss name stays.
        ("libstdc++fs.so", "/usr/lib/x86_64-linux-gnu/libstdc++fs.so", "BINARY"),
    ]
    dropped = [(f"sub/dir/{name}", f"/usr/lib/{name}", "BINARY") for name in HOST_PROVIDED]
    assert without_host_provided(dropped[:1] + kept + dropped[1:], platform="linux") == kept


@pytest.mark.skipif(sys.platform != "linux", reason="checks a Linux bundle's soname layout")
def test_the_bundle_checks_name_each_host_library_found_and_pass_without_any(tmp_path, capsys):
    contents = tmp_path / "daubED" / vfb.CONTENTS_DIR
    (contents / "PyQt5").mkdir(parents=True)
    (contents / "libpython3.11.so.1.0").write_bytes(b"")
    executable = tmp_path / "daubED" / "daubED"
    assert bundled_host_provided(contents) == []
    assert vfb._check_host_runtime(executable) == 0
    assert host_runtime_errors(contents) == []

    (contents / "libexpat.so.1").write_bytes(b"")
    (contents / "PyQt5" / "libstdc++.so.6").symlink_to("../libpython3.11.so.1.0")
    # A soname symlink whose target was filtered out dangles, and still counts.
    (contents / "libgcc_s.so.1").symlink_to("libgcc_s.so.1.missing")
    assert bundled_host_provided(contents) == [
        "PyQt5/libstdc++.so.6",
        "libexpat.so.1",
        "libgcc_s.so.1",
    ]
    assert vfb._check_host_runtime(executable) == 1
    assert "BUNDLED  libexpat.so.1" in capsys.readouterr().out
    (error, *_) = host_runtime_errors(contents)
    assert "PyQt5/libstdc++.so.6 is bundled" in error
