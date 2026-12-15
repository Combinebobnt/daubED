"""Saving, and specifically the ways saving goes wrong.

The one verification bullet in this project's plan that had never been
exercised, because until now nothing called the save path but tests that saved
once into a clean temporary directory.

**The property being defended is not "the save succeeds".** It is that a save
which *fails* leaves the file that was already there untouched. This program
exists partly because saving was unreliable elsewhere, so a truncated original
is the worst outcome in the whole program, worse than any crash.
"""

from __future__ import annotations

import os
import stat
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from daubed.core.document import Document
from daubed.core.geometry import Size
from daubed.core.history import commands
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.io import atomic, png_doc

SIZE = Size(8, 6)
ROOT = Path(__file__).resolve().parent.parent


def make_palette(n: int = 8) -> Palette:
    entries = np.zeros((n, 4), dtype=np.uint8)
    for i in range(n):
        entries[i] = (i * 30, 255 - i * 20, i * 7, 255)
    entries[0, 3] = 0
    return Palette(entries=entries, trns_length=n)


def make_doc() -> Document:
    palette = make_palette()
    pixels = np.arange(SIZE.h * SIZE.w, dtype=np.uint8).reshape(SIZE.h, SIZE.w) % 8
    return Document(
        size=SIZE,
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=pixels, name="Background")],
        palette=palette,
    )


@pytest.fixture
def saved(tmp_path):
    """A document already written to disk, and its path."""
    doc = make_doc()
    path = tmp_path / "sprite.png"
    png_doc.save(doc, path)
    return doc, path


def test_saving_repeatedly_in_one_process_stays_identical(saved):
    """The blind spot this repo has shipped twice: every previous test saved
    exactly once, and both defects that got through needed a second call."""
    doc, path = saved
    first = path.read_bytes()
    for _ in range(4):
        png_doc.save(doc, path)
    assert path.read_bytes() == first
    reloaded = png_doc.load(path)
    np.testing.assert_array_equal(reloaded.layers[0].pixels, doc.layers[0].pixels)


def test_save_then_save_as_then_save_again(tmp_path):
    """Three writes to two names, which is the real Save As sequence, and the
    one where a path that is updated in the wrong order writes the second file
    over the first."""
    doc = make_doc()
    first = tmp_path / "one.png"
    second = tmp_path / "two.png"

    png_doc.save(doc, first)
    original = first.read_bytes()
    doc.layers[0].pixels[0, 0] = 5
    doc.layers[0].touch()
    png_doc.save(doc, second)
    png_doc.save(doc, second)

    assert first.read_bytes() == original, "Save As wrote over the original"
    assert png_doc.load(second).layers[0].pixels[0, 0] == 5


def test_overwriting_an_existing_file_replaces_it_completely(tmp_path):
    """A shorter image over a longer one. An in-place write that did not
    truncate would leave the tail of the old file behind, and PNG's chunk
    walker would read it as trailing garbage rather than fail."""
    path = tmp_path / "sprite.png"
    big = make_doc()
    png_doc.save(big, path)

    small = Document(
        size=Size(2, 2),
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=np.zeros((2, 2), np.uint8))],
        palette=make_palette(),
    )
    png_doc.save(small, path)
    reloaded = png_doc.load(path)
    assert reloaded.size == Size(2, 2)


def test_a_failed_write_leaves_the_original_file_intact(saved, monkeypatch):
    """**The one that matters.** `os.replace` is the last step of the atomic
    write, so failing it simulates the machine dying at the worst possible
    moment: the new file is complete, the old one is still in place, and the
    swap never happens.
    """
    doc, path = saved
    before = path.read_bytes()

    def explode(*args, **kwargs):
        raise OSError("simulated failure at the swap")

    monkeypatch.setattr(os, "replace", explode)
    with pytest.raises(OSError, match="simulated failure"):
        png_doc.save(doc, path)

    assert path.read_bytes() == before
    png_doc.load(path)  # and it is still a readable PNG, not just the right size


def test_a_failed_write_leaves_no_temporary_file_behind(saved, monkeypatch):
    """The `finally` that removes the temp file is the difference between one
    failed save and a directory slowly filling with debris."""
    doc, path = saved

    def explode(*args, **kwargs):
        raise OSError("simulated failure at the swap")

    monkeypatch.setattr(os, "replace", explode)
    with pytest.raises(OSError):
        png_doc.save(doc, path)

    assert sorted(p.name for p in path.parent.iterdir()) == [path.name]


def test_saving_into_a_read_only_directory_fails_without_damage(tmp_path):
    """A locked-down account, a full disk, a read-only mount. It must raise
    rather than half-write, and the directory must survive it."""
    directory = tmp_path / "locked"
    directory.mkdir()
    target = directory / "sprite.png"
    doc = make_doc()
    png_doc.save(doc, target)
    before = target.read_bytes()

    mode = directory.stat().st_mode
    directory.chmod(stat.S_IRUSR | stat.S_IXUSR)
    try:
        if os.access(directory, os.W_OK):
            pytest.skip("this filesystem or user ignores directory permissions")
        with pytest.raises(OSError):
            png_doc.save(doc, target)
        assert target.read_bytes() == before
    finally:
        directory.chmod(mode)


def test_the_temporary_file_is_written_beside_the_target(saved, monkeypatch):
    """Not in the system temp directory. `os.replace` is only atomic within one
    filesystem, and /tmp is routinely a different one, so a temp file
    elsewhere would degrade the atomic swap into a copy that can be
    interrupted."""
    doc, path = saved
    seen = {}
    real = os.replace

    def spy(src, dst):
        seen["src"] = Path(src)
        return real(src, dst)

    monkeypatch.setattr(os, "replace", spy)
    png_doc.save(doc, path)
    assert seen["src"].parent == path.parent


@pytest.mark.skipif(os.name != "posix", reason="POSIX permission bits")
def test_saving_over_a_file_keeps_its_permissions(tmp_path):
    """A temp file made by `tempfile` is 0600, so without the copy every save
    narrowed the user's file to owner-only."""
    path = tmp_path / "shared.bin"
    path.write_bytes(b"old")
    path.chmod(0o644)
    atomic.write_bytes(path, b"new")
    assert stat.S_IMODE(path.stat().st_mode) == 0o644
    path.chmod(0o604)
    atomic.write_bytes(path, b"newer")
    assert stat.S_IMODE(path.stat().st_mode) == 0o604


UMASK_SOURCE = """
import os, sys
from daubed.io import atomic
os.umask(0o027)
atomic.write_bytes(sys.argv[1], b"fresh")
"""


@pytest.mark.skipif(os.name != "posix", reason="POSIX permission bits")
def test_a_new_file_gets_the_mode_the_umask_implies(tmp_path):
    """In a subprocess because setting the umask is process-wide, and the
    suite's own workers create files concurrently."""
    path = tmp_path / "fresh.bin"
    subprocess.run(
        [sys.executable, "-c", UMASK_SOURCE, str(path)],
        cwd=str(ROOT),
        check=True,
    )
    assert path.read_bytes() == b"fresh"
    assert stat.S_IMODE(path.stat().st_mode) == 0o640


@pytest.mark.skipif(os.name != "posix", reason="symlinks need privileges on Windows")
def test_saving_through_a_symlink_replaces_its_target(tmp_path):
    real_dir = tmp_path / "real"
    real_dir.mkdir()
    target = real_dir / "sprite.bin"
    target.write_bytes(b"old")
    link = tmp_path / "link.bin"
    link.symlink_to(target)

    atomic.write_bytes(link, b"new")

    assert link.is_symlink()
    assert os.readlink(link) == str(target)
    assert target.read_bytes() == b"new"
    assert sorted(p.name for p in real_dir.iterdir()) == ["sprite.bin"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["link.bin", "real"]


@pytest.mark.skipif(os.name != "posix", reason="directory fsync is POSIX only")
def test_the_directory_is_fsynced_after_the_rename(tmp_path, monkeypatch):
    """The rename is a directory entry change, so a power loss can undo it
    unless the directory itself reaches the disk."""
    events = []
    real_replace, real_fsync = os.replace, os.fsync

    def replace(src, dst):
        events.append("replace")
        return real_replace(src, dst)

    def fsync(fd):
        if stat.S_ISDIR(os.fstat(fd).st_mode):
            events.append("fsync dir")
        return real_fsync(fd)

    monkeypatch.setattr(os, "replace", replace)
    monkeypatch.setattr(os, "fsync", fsync)
    atomic.write_bytes(tmp_path / "a.bin", b"x")
    assert events == ["replace", "fsync dir"]


@pytest.mark.skipif(os.name != "posix", reason="directory fsync is POSIX only")
def test_a_failed_directory_fsync_does_not_fail_the_save(tmp_path, monkeypatch):
    """By then the new bytes are in place, so an error would report a save
    that actually happened as one that did not."""
    real_fsync = os.fsync

    def fsync(fd):
        if stat.S_ISDIR(os.fstat(fd).st_mode):
            raise OSError("simulated directory fsync failure")
        return real_fsync(fd)

    monkeypatch.setattr(os, "fsync", fsync)
    path = tmp_path / "a.bin"
    atomic.write_bytes(path, b"x")
    assert path.read_bytes() == b"x"


def test_a_refused_replace_is_retried_where_retries_are_enabled(tmp_path, monkeypatch):
    """Enabled on Windows only, where a scanner briefly holding the new file
    open refuses the rename. Forced on here so it runs everywhere."""
    monkeypatch.setattr(atomic, "_REPLACE_RETRIES", 3)
    monkeypatch.setattr(atomic.time, "sleep", lambda s: None)
    real = os.replace
    refusals = [PermissionError("held open"), PermissionError("held open")]

    def flaky(src, dst):
        if refusals:
            raise refusals.pop()
        return real(src, dst)

    monkeypatch.setattr(os, "replace", flaky)
    # The timing bench reports this counter; it must count, never steer.
    monkeypatch.setattr(atomic, "replace_retries", 0)
    path = tmp_path / "a.bin"
    atomic.write_bytes(path, b"x")
    assert path.read_bytes() == b"x"
    assert atomic.replace_retries == 2

    refusals[:] = [PermissionError("held open")] * 4
    with pytest.raises(PermissionError):
        atomic.write_bytes(path, b"y")
    assert path.read_bytes() == b"x"
    assert atomic.replace_retries == 5
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a.bin"]


def test_the_clean_pointer_is_captured_after_the_save_not_before(tmp_path):
    """`sync_save_bit_depth` runs *inside* the save and can promote the depth
    and append a warning, so it bumps `Document.revision` during the write. A
    baseline taken beforehand would name a state the file does not contain,
    which is why the clean pointer is an item reference rather than a counter.
    """
    doc = make_doc()
    doc.save_bit_depth = 1  # too narrow for an 8-entry palette
    commands.set_layer_field(doc, 0, "name", "edited")
    assert not doc.history.is_clean

    revision = doc.revision
    png_doc.save(doc, tmp_path / "sprite.png")
    assert doc.revision > revision, "the save did not mutate the document"

    doc.history.mark_clean()
    assert doc.history.is_clean


def test_a_document_that_never_reached_disk_is_not_clean_after_a_failed_save(
    saved, monkeypatch
):
    """The window marks clean only on the success path. Pinned here because
    the failure is invisible: a document that believes it is saved closes
    without a prompt."""
    doc, path = saved
    commands.set_layer_field(doc, 0, "name", "edited")

    monkeypatch.setattr(
        os, "replace", lambda *a, **k: (_ for _ in ()).throw(OSError("nope"))
    )
    with pytest.raises(OSError):
        png_doc.save(doc, path)
    assert not doc.history.is_clean
