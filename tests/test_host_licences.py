"""`tools/host_licences.py`: licence texts for the CPython runtime and the
system libraries a frozen build carries from the build host.

Every test runs against a fake `/usr/share` tree and a fake owner lookup, so
nothing here depends on the host's dpkg database."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from tools.host_licences import (
    MANIFEST_NAME,
    PYTHON_LICENCE_NAME,
    HostLicences,
    _host_collection,
    cited_licences,
    owning_packages,
    parse_dpkg_search,
    parse_manifest,
    write_host_licences,
)

#: The tool looks owners up by the resolved POSIX paths of a Linux bundle, and
#: Windows resolves `/usr/lib/...` onto a drive, so no lookup ever matches.
LINUX_PATHS = pytest.mark.skipif(
    sys.platform != "linux", reason="resolves POSIX library paths of a Linux bundle"
)


def _query(table: dict[str, str | tuple[str, ...]]):
    """A fake dpkg lookup answering only the exact paths in `table`."""
    calls: list[list[Path]] = []

    def query(paths: list[Path]) -> dict[Path, tuple[str, ...]]:
        calls.append(list(paths))
        known = {Path(p): (o,) if isinstance(o, str) else o for p, o in table.items()}
        return {p: known[p] for p in paths if p in known}

    query.calls = calls
    return query


@pytest.fixture
def host(tmp_path):
    """A fake doc root, stdlib and site-packages."""
    doc_root = tmp_path / "share"
    (doc_root / "common-licenses").mkdir(parents=True)
    for name in ("Apache-2.0", "GPL-2", "LGPL-2.1", "MPL-1.1", "GPL-3"):
        (doc_root / "common-licenses" / name).write_text(f"{name} text\n")
    stdlib = tmp_path / "stdlib"
    stdlib.mkdir()
    (stdlib / "LICENSE.txt").write_text("PSF\n")
    site = tmp_path / "site-packages"
    site.mkdir()
    return doc_root, stdlib, site


def _package(doc_root: Path, name: str, text: str = "Plain notice.\n") -> None:
    directory = doc_root / "doc" / name
    directory.mkdir(parents=True)
    (directory / "copyright").write_text(text)


def _collect(host, binaries, query):
    doc_root, stdlib, site = host
    return _host_collection(binaries, site, stdlib, doc_root=doc_root, query=query)


@LINUX_PATHS
def test_wheel_content_is_skipped_and_host_content_listed(host):
    doc_root, _, site = host
    _package(doc_root, "libfoo1")
    wheel_lib = site / "pillow.libs" / "libbar.so.1"
    binaries = [
        ("libfoo.so.1", "/usr/lib/x86_64-linux-gnu/libfoo.so.1", "BINARY"),
        ("pillow.libs/libbar.so.1", str(wheel_lib), "BINARY"),
    ]
    files, gaps = _collect(
        host, binaries, _query({"/usr/lib/x86_64-linux-gnu/libfoo.so.1": "libfoo1"})
    )
    assert gaps == []
    manifest = parse_manifest(files[MANIFEST_NAME].decode())
    assert manifest == {"libfoo.so.1": ("libfoo1", ["debian-libfoo1-copyright"])}
    assert files["debian-libfoo1-copyright"] == b"Plain notice.\n"
    assert files[PYTHON_LICENCE_NAME] == b"PSF\n"


def test_a_usrmerge_alias_resolves_an_owner_recorded_under_slash_lib(host):
    doc_root, _, _ = host
    _package(doc_root, "libgcc-s1")
    binaries = [("libgcc_s.so.1", "/usr/lib/x86_64-linux-gnu/libgcc_s.so.1", "BINARY")]
    query = _query({"/lib/x86_64-linux-gnu/libgcc_s.so.1": "libgcc-s1"})
    files, gaps = _collect(host, binaries, query)
    assert gaps == []
    assert parse_manifest(files[MANIFEST_NAME].decode())["libgcc_s.so.1"][0] == "libgcc-s1"
    assert len(query.calls) == 1


@LINUX_PATHS
def test_the_first_candidate_with_an_owner_wins():
    src = Path("/usr/lib/libx.so")
    owners = owning_packages([src], _query({"/usr/lib/libx.so": "right", "/lib/libx.so": "wrong"}))
    assert owners == {src: ("right",)}


@LINUX_PATHS
def test_each_unsourced_file_is_one_gap_naming_it(host):
    doc_root, stdlib, _ = host
    (stdlib / "LICENSE.txt").unlink()
    binaries = [
        ("liborphan.so", "/opt/liborphan.so", "BINARY"),
        ("libnodoc.so", "/usr/lib/libnodoc.so", "BINARY"),
    ]
    _, gaps = _collect(host, binaries, _query({"/usr/lib/libnodoc.so": "libnodoc"}))
    assert len(gaps) == 3
    assert any("LICENSE.txt" in g for g in gaps)
    assert any(g.startswith("liborphan.so") and "no installed package" in g for g in gaps)
    assert any("libnodoc" in g and "copyright" in g for g in gaps)


@LINUX_PATHS
def test_several_owners_are_a_gap(host):
    binaries = [("libx.so", "/usr/lib/libx.so", "BINARY")]
    _, gaps = _collect(host, binaries, _query({"/usr/lib/libx.so": ("a", "b")}))
    assert gaps == ["libx.so (/usr/lib/libx.so) is claimed by several packages: a, b"]


def test_no_dpkg_is_exactly_one_gap(host):
    def missing(paths):
        raise FileNotFoundError("dpkg-query")

    binaries = [(f"lib{n}.so", f"/usr/lib/lib{n}.so", "BINARY") for n in range(5)]
    files, gaps = _collect(host, binaries, missing)
    assert len(gaps) == 1 and "dpkg-query" in gaps[0]
    assert MANIFEST_NAME not in files


def test_dpkg_search_output_is_parsed():
    stdout = (
        "libssl3:amd64: /usr/lib/x86_64-linux-gnu/libssl.so.3\n"
        "libc6:amd64, libc6:i386: /usr/share/doc/libc6\n"
        "diversion by dash from: /bin/sh\n"
        "diversion by dash to: /bin/sh.distrib\n"
        "local diversion from: /usr/bin/x\n"
        "local diversion to: /usr/bin/x.real\n"
        "python3.11-minimal: /usr/bin/python3.11\n"
    )
    assert parse_dpkg_search(stdout) == {
        Path("/usr/lib/x86_64-linux-gnu/libssl.so.3"): ("libssl3",),
        Path("/usr/share/doc/libc6"): ("libc6",),
        Path("/usr/bin/python3.11"): ("python3.11-minimal",),
    }
    assert parse_dpkg_search("a:amd64, b: /p\n") == {Path("/p"): ("a", "b")}


def test_dpkg_exit_one_is_a_miss_and_anything_higher_is_a_gap(host, monkeypatch):
    import subprocess

    import tools.host_licences as hl

    def run(returncode):
        out = "libx1: /usr/lib/libx.so\n"
        return lambda *a, **k: subprocess.CompletedProcess(a, returncode, out, "boom")

    monkeypatch.setattr(hl.subprocess, "run", run(1))
    assert hl._dpkg_owners([Path("/usr/lib/libx.so")]) == {Path("/usr/lib/libx.so"): ("libx1",)}
    monkeypatch.setattr(hl.subprocess, "run", run(2))
    binaries = [("libx.so", "/usr/lib/libx.so", "BINARY")]
    _, gaps = _collect(host, binaries, hl._dpkg_owners)
    assert gaps == ["dpkg-query failed: boom"]


# Each form below was copied from a real Debian 12 copyright file.
@pytest.mark.parametrize(
    "text, expected",
    [
        ("see `/usr/share/common-licenses/Apache-2.0'.", ["Apache-2.0"]),
        ("in `/usr/share/common-licenses/GPL-2'.", ["GPL-2"]),
        ("in /usr/share/common-licenses/GPL-2’.", ["GPL-2"]),
        ("in ‘/usr/share/common-licenses/LGPL-2.1’.", ["LGPL-2.1"]),
        ('found in "/usr/share/common-licenses/Apache-2.0".', ["Apache-2.0"]),
        ("in `/usr/share/common-licenses/GPL-2`", ["GPL-2"]),
        ("in `/usr/share/common-licenses/LGPL';", ["LGPL"]),
        ("at /usr/share/common-licenses/GPL-2.", ["GPL-2"]),
        (
            "`/usr/share/common-licenses/{MPL-1.1,GPL-2,LGPL-2.1}'.",
            ["MPL-1.1", "GPL-2", "LGPL-2.1"],
        ),
        ("can be found in /usr/share/common-licenses/ on Debian systems.", []),
    ],
)
def test_citations_are_parsed_from_every_quoted_form(text, expected):
    assert cited_licences(text) == expected


@LINUX_PATHS
def test_cited_texts_are_shipped_and_a_dangling_one_is_a_gap(host):
    doc_root, _, _ = host
    (doc_root / "common-licenses" / "GPL").symlink_to("GPL-3")
    _package(
        doc_root,
        "libffi8",
        "`/usr/share/common-licenses/{MPL-1.1,GPL-2,LGPL-2.1}'.\n"
        "`/usr/share/common-licenses/GPL'.\n"
        "`/usr/share/common-licenses/Nonesuch'.\n",
    )
    binaries = [("libffi.so.8", "/usr/lib/libffi.so.8", "BINARY")]
    files, gaps = _collect(host, binaries, _query({"/usr/lib/libffi.so.8": "libffi8"}))
    assert files["common-licenses-GPL"] == b"GPL-3 text\n"
    for name in ("MPL-1.1", "GPL-2", "LGPL-2.1"):
        assert files[f"common-licenses-{name}"] == f"{name} text\n".encode()
    (gap,) = gaps
    assert "Nonesuch" in gap
    (_, texts) = parse_manifest(files[MANIFEST_NAME].decode())["libffi.so.8"]
    assert texts[0] == "debian-libffi8-copyright"
    assert "common-licenses-GPL-2" in texts and "common-licenses-Nonesuch" not in texts


def test_an_existing_different_file_is_refused_and_left_alone(tmp_path):
    out = tmp_path / "third-party"
    out.mkdir()
    (out / "same").write_bytes(b"same")
    (out / "clash").write_bytes(b"theirs")
    plan = HostLicences({"same": b"same", "clash": b"ours", "new": b"new"}, ["earlier"])
    gaps = write_host_licences(plan, out)
    assert gaps[0] == "earlier"
    assert len(gaps) == 2 and "clash" in gaps[1]
    assert (out / "clash").read_bytes() == b"theirs"
    assert (out / "new").read_bytes() == b"new"


@LINUX_PATHS
def test_the_manifest_round_trips(host):
    doc_root, _, _ = host
    _package(doc_root, "libssl3", "`/usr/share/common-licenses/Apache-2.0'\n")
    _package(doc_root, "libpython3.11")
    binaries = [
        ("libssl.so.3", "/usr/lib/libssl.so.3", "BINARY"),
        ("libcrypto.so.3", "/usr/lib/libcrypto.so.3", "BINARY"),
        ("python3.11/lib-dynload/_ssl.so", "/usr/lib/python3.11/lib-dynload/_ssl.so", "EXTENSION"),
    ]
    query = _query(
        {
            "/usr/lib/libssl.so.3": "libssl3",
            "/usr/lib/libcrypto.so.3": "libssl3",
            "/usr/lib/python3.11/lib-dynload/_ssl.so": "libpython3.11",
        }
    )
    files, gaps = _collect(host, binaries, query)
    assert gaps == []
    ssl_texts = ["debian-libssl3-copyright", "common-licenses-Apache-2.0"]
    assert parse_manifest(files[MANIFEST_NAME].decode()) == {
        "libcrypto.so.3": ("libssl3", ssl_texts),
        "libssl.so.3": ("libssl3", ssl_texts),
        "python3.11/lib-dynload/_ssl.so": ("libpython3.11", ["debian-libpython3.11-copyright"]),
    }
