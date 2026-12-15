"""`packaging/collect_release_macos.sh`, driven on Linux over a fake `.app`
whose executable is a shell script, with stand-ins for the macOS tools it
calls (`ditto`, `codesign`, `sw_vers`, `shasum`) first on `PATH`. The fake
`ditto` zips symlinks as symlinks, as the real one does, unless told to
flatten them, which is the failure the symlink count exists to catch.

Not collected on Windows, for the reason `test_collect_release_windows.py`
gives; the build workflow's own collect step is the macOS evidence."""

from __future__ import annotations

import os
import plistlib
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

from tests.test_macos_bundle import thin

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "packaging" / "collect_release_macos.sh"
LABEL = "macos-arm64"
TEXTS = ("HOST-LIBRARIES.txt", "python-LICENSE.txt")

FAKE_DITTO = r"""#!PYTHON
import os, stat, sys, zipfile

args = sys.argv[1:]
src, dst = args[-2], args[-1]
if args[0] == "-c":
    parent = os.path.dirname(os.path.abspath(src))
    flatten = os.environ.get("FAKE_DITTO_FLATTEN") == "1"
    with zipfile.ZipFile(dst, "w") as archive:
        for directory, dirs, files in os.walk(src):
            for name in dirs + files:
                path = os.path.join(directory, name)
                member = os.path.relpath(path, parent)
                if os.path.islink(path) and not flatten:
                    info = zipfile.ZipInfo(member)
                    info.external_attr = (stat.S_IFLNK | 0o777) << 16
                    archive.writestr(info, os.readlink(path))
                elif os.path.isfile(path):
                    archive.write(path, member)
else:
    with zipfile.ZipFile(src) as archive:
        for info in archive.infolist():
            target = os.path.join(dst, info.filename)
            os.makedirs(os.path.dirname(target), exist_ok=True)
            mode = info.external_attr >> 16
            if stat.S_ISLNK(mode):
                os.symlink(archive.read(info).decode(), target)
            else:
                with open(target, "wb") as handle:
                    handle.write(archive.read(info))
                os.chmod(target, mode & 0o777 or 0o644)
"""
FAKE_TOOLS = {
    "codesign": '#!/bin/sh\necho "codesign $*" >&2\nexit "${FAKE_CODESIGN_EXIT:-0}"\n',
    "sw_vers": "#!/bin/sh\necho 'ProductName: macOS'\necho 'ProductVersion: 15.0'\n",
    "shasum": '#!/bin/sh\n[ "$1 $2" = "-a 256" ] || exit 9\nshift 2\nexec sha256sum "$@"\n',
}


def _tree(
    tmp_path: Path, *, self_check_exit: int = 0, without: str = "", onedir_extra: str = ""
) -> Path:
    """A copy of the script in a fake checkout holding a built `.app` and the
    onedir beside it, the app with every licence text but `without`, the
    onedir with every one plus `onedir_extra`."""
    root = tmp_path / "checkout"
    (root / "packaging").mkdir(parents=True)
    shutil.copy(SCRIPT, root / "packaging" / SCRIPT.name)
    (root / "tools").mkdir()
    (root / "tools" / "__init__.py").write_text("")
    shutil.copy(ROOT / "tools" / "macho.py", root / "tools" / "macho.py")
    (root / "daubed").mkdir()
    (root / "daubed" / "__init__.py").write_text('__version__ = "9.9-test"\n')
    (root / "LICENSE").write_text("GPL text\n")
    internal = root / "dist" / "daubED" / "_internal"
    internal.mkdir(parents=True)
    (internal / "libz.1.dylib").write_bytes(thin(minimum="11.0"))
    contents = root / "dist" / "daubED.app" / "Contents"
    third_party = contents / "Resources" / "third-party"
    third_party.mkdir(parents=True)
    (internal / "third-party").mkdir()
    shutil.copy(root / "LICENSE", contents / "Resources" / "LICENSE")
    for name in TEXTS:
        (internal / "third-party" / name).write_text(f"{name}\n")
        if name != without:
            (third_party / name).write_text(f"{name}\n")
    if onedir_extra:
        (internal / "third-party" / onedir_extra).write_text("text\n")
    with (contents / "Info.plist").open("wb") as handle:
        plistlib.dump({"LSMinimumSystemVersion": "11.0"}, handle)
    (contents / "Frameworks").mkdir()
    (contents / "Frameworks" / "LICENSE").symlink_to("../Resources/LICENSE")
    (contents / "MacOS").mkdir()
    exe = contents / "MacOS" / "daubED"
    exe.write_text(f"#!/bin/sh\necho SELF-CHECK $1\nexit {self_check_exit}\n")
    exe.chmod(0o755)
    return root


def _fake_bin(tmp_path: Path) -> Path:
    bin_dir = tmp_path / "fake-bin"
    bin_dir.mkdir(exist_ok=True)
    tools = {"ditto": FAKE_DITTO.replace("PYTHON", sys.executable), **FAKE_TOOLS}
    for name, body in tools.items():
        (bin_dir / name).write_text(body)
        (bin_dir / name).chmod(0o755)
    return bin_dir


def _run(root: Path, tmp_path: Path, **extra: str) -> subprocess.CompletedProcess:
    scratch = tmp_path / "scratch"
    scratch.mkdir(exist_ok=True)
    env = {k: v for k, v in os.environ.items() if k != "RUNNER_TEMP"}
    env.update(PYTHON=sys.executable, TMPDIR=str(scratch), **extra)
    env["PATH"] = f"{_fake_bin(tmp_path)}{os.pathsep}{env['PATH']}"
    return subprocess.run(
        ["bash", str(root / "packaging" / SCRIPT.name), LABEL],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )


if sys.platform != "win32":

    def test_it_writes_the_zip_build_info_and_sums_and_checks_the_unpacked_app(tmp_path):
        root = _tree(tmp_path)
        result = _run(root, tmp_path)
        assert result.returncode == 0, result.stderr
        release = root / "release"
        zip_name = f"daubED-9.9-test-{LABEL}.zip"
        info_name = f"daubED-9.9-test-{LABEL}.build-info.txt"
        assert sorted(p.name for p in release.iterdir()) == sorted(
            [zip_name, info_name, f"SHA256SUMS-{LABEL}"]
        )
        with zipfile.ZipFile(release / zip_name) as archive:
            names = archive.namelist()
        assert "daubED.app/Contents/MacOS/daubED" in names
        assert all(name.startswith("daubED.app/") for name in names)
        info = (release / info_name).read_text()
        assert "ProductVersion: 15.0" in info and "floor: 11.0" in info
        assert "Info.plist LSMinimumSystemVersion: 11.0" in info
        assert "HOST-LIBRARIES.txt\n" in info
        sums = (release / f"SHA256SUMS-{LABEL}").read_text()
        assert zip_name in sums and info_name in sums
        assert "with its 1 symlinks" in result.stdout
        assert "codesign --verify --deep --strict" in result.stderr
        assert "OK  the unpacked app passes its self-check" in result.stdout

    def test_a_zip_that_flattens_symlinks_is_refused(tmp_path):
        result = _run(_tree(tmp_path), tmp_path, FAKE_DITTO_FLATTEN="1")
        assert result.returncode != 0
        assert "the app has 1 symlinks and the unpacked zip 0" in result.stderr

    def test_a_signature_that_does_not_verify_fails_the_collection(tmp_path):
        result = _run(_tree(tmp_path), tmp_path, FAKE_CODESIGN_EXIT="1")
        assert result.returncode != 0
        assert "signature does not verify" in result.stderr

    def test_an_existing_release_folder_is_refused(tmp_path):
        root = _tree(tmp_path)
        (root / "release").mkdir()
        result = _run(root, tmp_path)
        assert result.returncode != 0
        assert "release already exists" in result.stderr

    def test_a_missing_licence_text_is_refused_before_anything_is_written(tmp_path):
        root = _tree(tmp_path, without="python-LICENSE.txt")
        result = _run(root, tmp_path)
        assert result.returncode != 0
        assert "python-LICENSE.txt is missing or empty" in result.stderr
        assert not (root / "release").exists()

    def test_an_app_missing_a_licence_text_the_onedir_holds_is_refused(tmp_path):
        root = _tree(tmp_path, onedir_extra="numpy-LICENSE.txt")
        result = _run(root, tmp_path)
        assert result.returncode != 0
        assert "differs from the onedir's checked licence texts" in result.stderr
        assert not (root / "release").exists()

    def test_a_failing_self_check_fails_the_collection(tmp_path):
        root = _tree(tmp_path, self_check_exit=3)
        result = _run(root, tmp_path)
        assert result.returncode != 0
        assert "the unpacked app failed its self-check" in result.stderr
        assert "SELF-CHECK --self-check" in result.stderr
