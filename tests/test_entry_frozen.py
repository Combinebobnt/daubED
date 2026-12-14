"""The frozen build's own self-check, loaded by path since `packaging/` is not
a package. Default tier: only the parts that need no bundle."""

from __future__ import annotations

import importlib.util
from pathlib import Path

ENTRY_PATH = Path(__file__).resolve().parent.parent / "packaging" / "entry_frozen.py"


def _load_entry_frozen():
    spec = importlib.util.spec_from_file_location("entry_frozen_under_test", ENTRY_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_codec_check_accepts_a_read_only_codec(capsys):
    """DDS is deliberately read-only (`CANNOT_WRITE`, no `save`/`losses`), so a
    check demanding the write members of every codec reports it `FAILED`. The
    exception has to be the codec's own `WRITABLE` flag, as the contract walk
    in `test_formats.py` makes it."""
    entry = _load_entry_frozen()
    failures: list[str] = []
    entry._check_daubed_codecs(failures)
    assert failures == []
    assert "OK  codec .dds" in capsys.readouterr().out


def test_the_codec_check_still_rejects_a_writable_codec_missing_save(monkeypatch, capsys):
    """The other direction, so the exception cannot quietly become 'skip the
    write members everywhere'."""
    import types

    from daubed.io import formats

    stub = types.SimpleNamespace(
        FORMAT_NAME="Stub", WRITABLE=True, load=lambda: None, losses=lambda d: ()
    )
    monkeypatch.setitem(formats.CODECS, ".stub", stub)
    entry = _load_entry_frozen()
    failures: list[str] = []
    entry._check_daubed_codecs(failures)
    assert failures == ["codec .stub: FAILED"]
    capsys.readouterr()


def test_the_help_check_passes_on_the_shipped_pages_and_their_images(capsys):
    entry = _load_entry_frozen()
    failures: list[str] = []
    entry._check_help_pages(failures)
    assert failures == []
    assert " images" in capsys.readouterr().out


def test_the_help_check_fails_when_a_referenced_image_did_not_ship(monkeypatch, tmp_path, capsys):
    """The pages copied with one referenced image missing: every page still
    loads, so only the image check can say what is missing."""
    import shutil

    from daubed.ui import help_pages

    shipped = help_pages.help_directory()
    for page in shipped.iterdir():
        if page.suffix == ".md":
            shutil.copy(page, tmp_path / page.name)
    shutil.copytree(shipped / "images", tmp_path / "images")
    gone = tmp_path / "images" / "02-tools-mirror.png"
    gone.unlink()
    monkeypatch.setattr(help_pages, "help_directory", lambda: tmp_path)
    entry = _load_entry_frozen()
    failures: list[str] = []
    entry._check_help_pages(failures)
    assert len(failures) == 1
    assert "02-tools: images/02-tools-mirror.png" in failures[0]
    capsys.readouterr()


def test_the_codec_check_rejects_a_read_only_codec_that_has_a_write_member(monkeypatch, capsys):
    import types

    from daubed.io import formats

    stub = types.SimpleNamespace(
        FORMAT_NAME="Stub", WRITABLE=False, load=lambda: None, save=lambda: None
    )
    monkeypatch.setitem(formats.CODECS, ".stub", stub)
    entry = _load_entry_frozen()
    failures: list[str] = []
    entry._check_daubed_codecs(failures)
    assert failures == ["codec .stub: FAILED"]
    capsys.readouterr()
