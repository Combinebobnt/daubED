"""The corpus harness's own reader and comparisons, over synthetic files so
it never skips."""

from __future__ import annotations

import zipfile
import zlib

import numpy as np

from daubed.io import png_doc
from daubed.io.png_chunks import Chunk
from tests import icc_fixture, png_fixtures
from tools.corpus_roundtrip import PNG_SIGNATURE, check_one, iter_corpus, iter_source, main


def _write_zip(path, members):
    with zipfile.ZipFile(path, "w") as zf:
        for name, data in members.items():
            zf.writestr(name, data)


def test_an_archive_rewritten_mid_iteration_does_not_break_the_run(tmp_path):
    # Members well past the 8 KiB file read buffer: a small archive is served
    # whole from that buffer, which hides a lazy reader behind stale bytes.
    first, second = b"first" * 20000, b"second" * 20000
    archive = tmp_path / "corpus.pk3"
    _write_zip(archive, {"a.png": first, "b.png": second})

    it = iter_corpus(archive)
    assert next(it) == ("a.png", first)
    # Rewritten in place, as a pk3 rebuild does, so the old member offsets
    # now point at different bytes.
    _write_zip(archive, {"zzz_padding.txt": b"x" * 37, "c.png": b"third" * 60000})

    assert list(it) == [("b.png", second)]


def test_only_png_members_are_yielded_in_name_order(tmp_path):
    archive = tmp_path / "corpus.pk3"
    _write_zip(archive, {"b.PNG": b"b", "notes.txt": b"n", "a.png": b"a"})

    assert list(iter_corpus(archive)) == [("a.png", b"a"), ("b.PNG", b"b")]


def test_an_extensionless_png_lump_is_yielded_by_its_signature(tmp_path):
    """Doom mods ship PNG lumps with no extension; a non-PNG one stays out."""
    lump = PNG_SIGNATURE + b"lump"
    archive = tmp_path / "corpus.pk3"
    _write_zip(archive, {"lumps/png-lump": lump, "lumps/raw-picture": b"\x40\x00\x80\x00"})
    assert list(iter_corpus(archive)) == [("lumps/png-lump", lump)]

    tree = tmp_path / "tree"
    (tree / "lumps").mkdir(parents=True)
    (tree / "lumps" / "png-lump").write_bytes(lump)
    (tree / "lumps" / "raw-picture").write_bytes(b"\x40\x00\x80\x00")
    assert list(iter_corpus(tree)) == [("lumps/png-lump", lump)]


def test_with_no_path_the_harness_reads_the_generated_corpus(tmp_path):
    from tools.make_corpus import corpus_files

    assert list(iter_source(None)) == [(f.name, f.data) for f in corpus_files()]
    archive = tmp_path / "corpus.zip"
    _write_zip(archive, {"a.png": b"a"})
    assert list(iter_source(archive)) == [("a.png", b"a")]


def test_the_command_line_runs_the_generated_corpus_by_default(capsys):
    assert main(["--limit", "3"]) == 0
    assert "3 files checked, 3 passed, 0 failed" in capsys.readouterr().out


def _p3_png() -> bytes:
    payload = b"Display P3\x00\x00" + zlib.compress(icc_fixture.p3_profile())
    return png_fixtures.build_png(
        2, 2, 8, 2, np.full((2, 2, 3), 90, dtype=np.uint8),
        extra_chunks=(
            ("before_plte", "iCCP", payload),
            ("before_plte", "gAMA", bytes((0, 0, 177, 143))),
        ),
    )


def _legs(tmp_path) -> dict:
    return dict(via_document=True, via_native=tmp_path, via_apng=tmp_path)


def test_a_tagged_file_passes_every_leg_with_a_colour_check(tmp_path):
    result = check_one("p3.png", _p3_png(), **_legs(tmp_path))
    assert result["ok"], result


def test_an_iccp_rewritten_under_another_name_fails_the_colour_check(
    tmp_path, monkeypatch
):
    """The positive control for the colour comparison: the save rewrites the
    `iCCP` under a fixed name, which keeps the chunk's type, slot and order,
    so every check that compares only chunk names stays green."""
    real = png_doc._save_consequences

    def renaming(*args, **kwargs):
        order, ancillary = real(*args, **kwargs)
        renamed = [
            Chunk("iCCP", b"ICC Profile" + c.data[c.data.index(b"\x00"):])
            if c.type == "iCCP" else c
            for c in ancillary
        ]
        return order, renamed

    monkeypatch.setattr(png_doc, "_save_consequences", renaming)
    result = check_one("p3.png", _p3_png(), **_legs(tmp_path))
    assert {"doc:colour", "native:colour", "apng:colour"} <= set(result["mismatches"])
    assert not {m for m in result["mismatches"] if "ancillary" in m}


def test_a_rewritten_gama_fails_the_colour_check(monkeypatch):
    """gAMA 1.8 in place of 2.2: same chunk, same slot, another claim."""
    real = png_doc._save_consequences

    def rewriting(*args, **kwargs):
        order, ancillary = real(*args, **kwargs)
        gamma_18 = Chunk("gAMA", bytes((0, 0, 217, 3)))
        return order, [gamma_18 if c.type == "gAMA" else c for c in ancillary]

    monkeypatch.setattr(png_doc, "_save_consequences", rewriting)
    result = check_one("p3.png", _p3_png(), via_document=True)
    assert result["mismatches"] == ["doc:colour"]
