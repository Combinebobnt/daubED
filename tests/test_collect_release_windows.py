"""`packaging/collect_release_windows.sh`, driven on a POSIX system over a fake
onedir whose `daubED.exe` is a shell script, so the zip, the checks on the
unpacked archive and the refusals run without a Windows build.

On Windows the stub cannot run and a bare `bash` from `subprocess` resolves to
System32's WSL launcher, so these tests are not collected there at all; the
build workflow's own collect step is the Windows evidence."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "packaging" / "collect_release_windows.sh"
LABEL = "windows-x86_64"
TEXTS = ("HOST-LIBRARIES.txt", "python-LICENSE.txt", "MSVC-RUNTIME.txt")


def _tree(tmp_path: Path, *, self_check_exit: int = 0, without: str = "") -> Path:
    """A copy of the script in a fake checkout holding a frozen onedir, with
    every licence text but `without`."""
    root = tmp_path / "checkout"
    (root / "packaging").mkdir(parents=True)
    shutil.copy(SCRIPT, root / "packaging" / SCRIPT.name)
    (root / "daubed").mkdir()
    (root / "daubed" / "__init__.py").write_text('__version__ = "9.9-test"\n')
    (root / "LICENSE").write_text("GPL text\n")
    bundle = root / "dist" / "daubED"
    third_party = bundle / "_internal" / "third-party"
    third_party.mkdir(parents=True)
    shutil.copy(root / "LICENSE", bundle / "_internal" / "LICENSE")
    for name in TEXTS:
        if name != without:
            (third_party / name).write_text(f"{name}\n")
    exe = bundle / "daubED.exe"
    exe.write_text(f"#!/bin/sh\necho SELF-CHECK $1\nexit {self_check_exit}\n")
    exe.chmod(0o755)
    return root


def _run(root: Path, tmp_path: Path) -> subprocess.CompletedProcess:
    scratch = tmp_path / "scratch"
    scratch.mkdir(exist_ok=True)
    env = {k: v for k, v in os.environ.items() if k != "RUNNER_TEMP"}
    env.update(PYTHON=sys.executable, TMPDIR=str(scratch))
    return subprocess.run(
        ["bash", str(root / "packaging" / SCRIPT.name), LABEL],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )


if sys.platform != "win32":

    def test_it_writes_the_zip_build_info_and_sums_and_checks_the_unpacked_zip(tmp_path):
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
        assert "daubED/daubED.exe" in names
        assert all(name.startswith("daubED/") for name in names)
        info = (release / info_name).read_text()
        assert "== interpreter" in info and "HOST-LIBRARIES.txt\n" in info
        sums = (release / f"SHA256SUMS-{LABEL}").read_text()
        assert zip_name in sums and info_name in sums
        assert "OK  the unpacked zip passes its self-check" in result.stdout

    def test_an_existing_release_folder_is_refused(tmp_path):
        root = _tree(tmp_path)
        (root / "release").mkdir()
        result = _run(root, tmp_path)
        assert result.returncode != 0
        assert "release already exists" in result.stderr

    def test_a_missing_licence_text_is_refused_before_anything_is_written(tmp_path):
        root = _tree(tmp_path, without="MSVC-RUNTIME.txt")
        result = _run(root, tmp_path)
        assert result.returncode != 0
        assert "MSVC-RUNTIME.txt is missing or empty" in result.stderr
        assert not (root / "release").exists()

    def test_a_failing_self_check_fails_the_collection(tmp_path):
        root = _tree(tmp_path, self_check_exit=3)
        result = _run(root, tmp_path)
        assert result.returncode != 0
        assert "the unpacked zip failed its self-check" in result.stderr
        assert "SELF-CHECK --self-check" in result.stderr
