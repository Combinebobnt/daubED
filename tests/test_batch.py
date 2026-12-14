"""The headless `--run-script` batch entry, in process: dry run, `--output`
and `--in-place`, per-file isolation, what saves, losses, lump palettes,
usage errors and the two streams.

Indexed fixtures put the transparent index at 5, not 0, so a blank written as
zeros would show up as a change rather than passing as transparent."""

from __future__ import annotations

import json
import textwrap
from pathlib import Path

import numpy as np
import pytest

from daubed import batch
from daubed.core.document import Document
from daubed.core.geometry import Size
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.io import formats

TRANSPARENT = 5

#: Writes index 3 at the top-left corner through the recorded path.
EDIT = """
with daub.edit_pixels() as pixels:
    pixels[0, 0] = 3
"""


@pytest.fixture(autouse=True)
def _addons_wanted(monkeypatch, tmp_path):
    # The developer's shell may carry either; each test that wants one sets it.
    monkeypatch.delenv("DAUBED_NO_ADDONS", raising=False)
    empty = tmp_path / "no-addons-here"
    empty.mkdir()
    monkeypatch.setenv("DAUBED_ADDON_PATH", str(empty))


def _palette(n: int = 16) -> Palette:
    entries = np.zeros((n, 4), dtype=np.uint8)
    entries[:, 0] = np.arange(n) * 16 % 256
    entries[:, 1] = 255 - np.arange(n) * 16 % 256
    entries[:, 2] = (np.arange(n) * 37) % 256
    entries[:, 3] = 255
    entries[TRANSPARENT, 3] = 0
    return Palette(entries=entries, trns_length=TRANSPARENT + 1)


def _indexed(w: int = 8, h: int = 6, n: int = 16) -> Document:
    pixels = (np.arange(w * h).reshape(h, w) % 16).astype(np.uint8)
    pixels[pixels == TRANSPARENT] = 0
    pixels[0, 0] = 1
    return Document(
        size=Size(w, h),
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=pixels, name="L0")],
        palette=_palette(n),
    )


#: The pixel value at (0, 1) that tells a script it was handed the second file.
MARK = 9


def _marked() -> Document:
    document = _indexed()
    document.layers[0].pixels[0, 1] = MARK
    return document


def _image(directory: Path, name: str, document: Document | None = None) -> Path:
    path = directory / name
    formats.save_any(_indexed() if document is None else document, path)
    return path


def _script(tmp_path: Path, body: str, name: str = "fix.py") -> Path:
    path = tmp_path / name
    path.write_text(textwrap.dedent(body))
    return path


def _run(script: Path, *args) -> int:
    return batch.main(["daubed", "--run-script", str(script), *map(str, args)])


def _pixels(path: Path) -> np.ndarray:
    return formats.load_any(path).layers[0].pixels


def _listing(directory: Path) -> dict:
    return {path.name: path.read_bytes() for path in sorted(directory.iterdir())}


@pytest.fixture
def inputs(tmp_path):
    directory = tmp_path / "in"
    directory.mkdir()
    return directory


# ----------------------------------------------------------------------
# Dispatch
# ----------------------------------------------------------------------
@pytest.mark.parametrize(
    "argv, wanted",
    [
        (["daubed", "--run-script", "s.py"], True),
        (["daubed", "--run-script=s.py", "a.png"], True),
        (["daubed", "a.png"], False),
        (["--run-script"], False),
    ],
)
def test_wants_batch_reads_the_flag_past_the_program_name(argv, wanted):
    assert batch.wants_batch(argv) is wanted


# ----------------------------------------------------------------------
# Where things are written
# ----------------------------------------------------------------------
def test_a_dry_run_writes_nothing(tmp_path, inputs):
    """Control: default the write mode to in place."""
    source = _image(inputs, "a.png")
    before = _listing(inputs)
    assert _run(_script(tmp_path, EDIT), source) == batch.EXIT_OK
    assert _listing(inputs) == before
    assert sorted(path.name for path in tmp_path.iterdir()) == ["fix.py", "in", "no-addons-here"]


def test_output_writes_the_changed_file_and_leaves_the_input_alone(tmp_path, inputs):
    changed = _image(inputs, "a.png")
    untouched = _image(inputs, "b.png", _marked())
    original = changed.read_bytes()
    script = _script(
        tmp_path,
        """
        if daub.document.layers[0].pixels[0, 1] != MARK:
            with daub.edit_pixels() as pixels:
                pixels[0, 0] = 3
        """.replace("MARK", str(MARK)),
    )
    out = tmp_path / "out" / "nested"

    assert _run(script, "--output", out, changed, untouched) == batch.EXIT_OK
    assert changed.read_bytes() == original
    assert sorted(path.name for path in out.iterdir()) == ["a.png"]
    expected = _indexed().layers[0].pixels.copy()
    expected[0, 0] = 3
    np.testing.assert_array_equal(_pixels(out / "a.png"), expected)


def test_in_place_rewrites_the_input_through_the_atomic_save(tmp_path, inputs, monkeypatch):
    from daubed.io import atomic

    source = _image(inputs, "a.png")
    replaced = []
    real_replace = atomic.os.replace

    def spy(src, dst):
        replaced.append(Path(dst))
        return real_replace(src, dst)

    monkeypatch.setattr(atomic.os, "replace", spy)
    assert _run(_script(tmp_path, EDIT), "--in-place", source) == batch.EXIT_OK
    assert replaced == [source]
    assert _pixels(source)[0, 0] == 3
    assert sorted(path.name for path in inputs.iterdir()) == ["a.png"]


def test_one_failing_file_fails_alone(tmp_path, inputs, capsys):
    """Control: return 0 whatever failed."""
    a = _image(inputs, "a.png")
    b = _image(inputs, "b.png", _marked())
    script = _script(
        tmp_path,
        """
        with daub.edit_pixels() as pixels:
            pixels[0, 0] = 3
        if daub.document.layers[0].pixels[0, 1] == MARK:
            raise RuntimeError("not this one")
        """.replace("MARK", str(MARK)),
    )
    out = tmp_path / "out"

    assert _run(script, "--output", out, a, b) == batch.EXIT_FAILED
    assert sorted(path.name for path in out.iterdir()) == ["a.png"]
    err = capsys.readouterr().err
    assert "b.png: " in err and "not this one" in err


def test_a_write_that_bypasses_daub_is_saved_and_reported(tmp_path, inputs, capsys):
    source = _image(inputs, "a.png")
    script = _script(tmp_path, "daub.document.active_layer.pixels[0, 0] = 4\n")
    out = tmp_path / "out"

    assert _run(script, "--output", out, source) == batch.EXIT_OK
    assert _pixels(out / "a.png")[0, 0] == 4
    assert "changed outside undo" in capsys.readouterr().err


# ----------------------------------------------------------------------
# Documents the script opens
# ----------------------------------------------------------------------
def test_a_file_the_script_opens_is_saved_beside_the_others(tmp_path, inputs):
    a = _image(inputs, "a.png")
    side = _image(inputs, "side.png")
    script = _script(
        tmp_path,
        f"""
        opened = daub.open_path({str(side)!r})
        with daub.edit_pixels(document=opened) as pixels:
            pixels[0, 0] = 2
        """,
    )
    out = tmp_path / "out"

    assert _run(script, "--output", out, a) == batch.EXIT_OK
    assert sorted(path.name for path in out.iterdir()) == ["side.png"]
    assert _pixels(out / "side.png")[0, 0] == 2


def test_a_built_document_has_no_name_to_save_under(tmp_path, inputs, capsys):
    a = _image(inputs, "a.png")
    script = _script(
        tmp_path,
        """
        import numpy as np
        from daubed.core.document import Document
        from daubed.core.geometry import Size
        from daubed.core.layer import Layer, PixelKind

        built = daub.open_document(Document(
            size=Size(2, 2),
            kind=PixelKind.RGBA8,
            layers=[Layer(pixels=np.zeros((2, 2, 4), dtype=np.uint8), name="B")],
        ))
        with daub.edit_pixels(document=built) as pixels:
            pixels[0, 0] = 255
        """,
    )
    out = tmp_path / "out"

    assert _run(script, "--output", out, a) == batch.EXIT_FAILED
    assert list(out.iterdir()) == []
    assert "an untitled image: not saved, it has no file name" in capsys.readouterr().err


def test_a_document_built_whole_before_opening_still_fails_to_save(tmp_path, inputs, capsys):
    """Built first and opened last, it is marked unchanged, but it was never
    on disk. Control: report only changed untitled documents."""
    a = _image(inputs, "a.png")
    script = _script(
        tmp_path,
        """
        import numpy as np
        from daubed.core.document import Document
        from daubed.core.geometry import Size
        from daubed.core.layer import Layer, PixelKind

        daub.open_document(Document(
            size=Size(2, 2),
            kind=PixelKind.RGBA8,
            layers=[Layer(pixels=np.full((2, 2, 4), 255, dtype=np.uint8), name="B")],
        ))
        """,
    )
    out = tmp_path / "out"

    assert _run(script, "--output", out, a) == batch.EXIT_FAILED
    assert "an untitled image: not saved, it has no file name" in capsys.readouterr().err
    # A dry run has nothing to save, so nothing fails.
    assert _run(script, a) == batch.EXIT_OK


def test_a_file_the_script_cannot_open_fails_the_batch(tmp_path, inputs, capsys):
    a = _image(inputs, "a.png")
    missing = inputs / "missing.png"
    script = _script(tmp_path, f"assert daub.open_path({str(missing)!r}) is None\n")

    assert _run(script, a) == batch.EXIT_FAILED
    assert "missing.png: could not open" in capsys.readouterr().err


def test_an_input_that_cannot_be_opened_fails_alone(tmp_path, inputs, capsys):
    bad = inputs / "bad.png"
    bad.write_bytes(b"not a PNG at all")
    good = _image(inputs, "good.png")
    out = tmp_path / "out"

    assert _run(_script(tmp_path, EDIT), "--output", out, bad, good) == batch.EXIT_FAILED
    assert sorted(path.name for path in out.iterdir()) == ["good.png"]
    assert "bad.png: could not open" in capsys.readouterr().err


def test_an_interrupt_stops_the_batch_and_keeps_what_was_saved(tmp_path, inputs):
    a = _image(inputs, "a.png")
    b = _image(inputs, "b.png", _marked())
    c = _image(inputs, "c.png")
    script = _script(
        tmp_path,
        """
        with daub.edit_pixels() as pixels:
            pixels[0, 0] = 3
        if daub.document.layers[0].pixels[0, 1] == MARK:
            raise KeyboardInterrupt
        """.replace("MARK", str(MARK)),
    )
    out = tmp_path / "out"

    assert _run(script, "--output", out, a, b, c) == batch.EXIT_INTERRUPTED
    assert sorted(path.name for path in out.iterdir()) == ["a.png"]


def test_a_closed_stdout_stops_the_batch_without_a_crash(tmp_path, inputs, monkeypatch, capsys):
    a = _image(inputs, "a.png")
    b = _image(inputs, "b.png")

    class ClosedPipe:
        def write(self, text):
            raise BrokenPipeError

        def flush(self):
            raise BrokenPipeError

    monkeypatch.setattr(batch.sys, "stdout", ClosedPipe())
    out = tmp_path / "out"
    script = _script(tmp_path, 'print("x")\n' + EDIT)

    assert _run(script, "--output", out, a, b) == batch.EXIT_FAILED
    assert list(out.iterdir()) == []
    assert "standard output was closed" in capsys.readouterr().err


def test_with_no_files_the_script_runs_once_and_can_open_its_own(tmp_path, inputs):
    side = _image(inputs, "side.png")
    script = _script(
        tmp_path,
        f"""
        assert daub.document is None
        opened = daub.open_path({str(side)!r})
        with daub.edit_pixels(document=opened) as pixels:
            pixels[0, 0] = 2
        """,
    )
    out = tmp_path / "out"

    assert _run(script, "--output", out) == batch.EXIT_OK
    assert _pixels(out / "side.png")[0, 0] == 2


def test_a_second_save_to_one_target_is_refused(tmp_path, inputs, capsys):
    a = _image(inputs, "a.png")
    script = _script(
        tmp_path,
        f"""
        again = daub.open_path({str(a)!r})
        for document in daub.documents:
            with daub.edit_pixels(document=document) as pixels:
                pixels[0, 0] = 2
        """,
    )
    out = tmp_path / "out"

    assert _run(script, "--output", out, a) == batch.EXIT_FAILED
    assert "was already written by this batch" in capsys.readouterr().err


# ----------------------------------------------------------------------
# Losses
# ----------------------------------------------------------------------
ADD_LAYER = """
import numpy as np
from daubed.core.layer import Layer

document = daub.document
daub.commands.add_layer(
    document, Layer(pixels=np.zeros_like(document.layers[0].pixels), name="More")
)
"""


def test_a_save_that_would_flatten_is_refused_unless_accepted(tmp_path, inputs, capsys):
    """Control: skip the loss check."""
    source = _image(inputs, "a.png")
    script = _script(tmp_path, ADD_LAYER)
    out = tmp_path / "out"

    assert _run(script, "--output", out, source) == batch.EXIT_FAILED
    assert list(out.iterdir()) == []
    err = capsys.readouterr().err
    assert "--accept-losses" in err and "cannot hold a layer stack" in err

    assert _run(script, "--output", out, "--accept-losses", source) == batch.EXIT_OK
    assert (out / "a.png").exists()


def test_an_output_over_a_multi_size_icon_names_the_sizes_it_would_remove(
    tmp_path, inputs, capsys
):
    """Control: `formats.losses_for` stops passing the target. The input holds
    one size and carries none of its own, so only the file already in the
    output folder can name these."""
    import ico_fixtures as fx

    from daubed.io.ico_codec import parse_directory

    source = _image(inputs, "app.ico")
    assert formats.load_any(source).other_icon_sizes is None
    out = tmp_path / "out"
    out.mkdir()
    existing = fx.container(
        [
            fx.entry_spec(fx.dib([[0] * 16] * 16, 4, palette=[(255, 0, 0)]), 16, 16, bits=4),
            fx.entry_spec(fx.dib([[(0, 255, 0, 255)] * 32] * 32, 32), 32, 32),
        ]
    )
    (out / "app.ico").write_bytes(existing)
    script = _script(tmp_path, EDIT)

    assert _run(script, "--output", out, source) == batch.EXIT_FAILED
    assert (out / "app.ico").read_bytes() == existing
    err = capsys.readouterr().err
    assert "--accept-losses" in err and "being saved over" in err and "(16x16, 32x32)" in err

    assert _run(script, "--output", out, "--accept-losses", source) == batch.EXIT_OK
    assert len(parse_directory((out / "app.ico").read_bytes())[1]) == 1


def test_in_place_over_a_multi_page_tiff_names_the_pages_it_would_remove(
    tmp_path, inputs, capsys
):
    """Control: `formats.losses_for` stops passing the target. Each input is
    written back over itself, so the file being saved over is the one opened."""
    import tiff_fixtures as fx

    from daubed.io.tiff_codec import peek_page_count

    source = inputs / "scan.tif"
    original = fx.build([fx.page([[i] * 8] * 6) for i in range(3)])
    source.write_bytes(original)
    script = _script(tmp_path, EDIT)

    assert _run(script, "--in-place", source) == batch.EXIT_FAILED
    assert source.read_bytes() == original
    err = capsys.readouterr().err
    assert "--accept-losses" in err and "being saved over holds 3 pages" in err

    assert _run(script, "--in-place", "--accept-losses", source) == batch.EXIT_OK
    assert peek_page_count(source) == 1


def test_a_layered_format_keeps_the_new_layer_without_the_flag(tmp_path, inputs):
    from tests.ops_fixtures import rgba_doc

    source = _image(inputs, "a.ora", rgba_doc())
    out = tmp_path / "out"

    assert _run(_script(tmp_path, ADD_LAYER), "--output", out, source) == batch.EXIT_OK
    assert len(formats.load_any(out / "a.ora").layers) == 2


def test_a_read_only_format_is_not_saved(tmp_path, inputs, capsys, monkeypatch):
    from daubed.io import dds_doc

    source = inputs / "a.dds"
    source.write_bytes(b"")
    monkeypatch.setattr(dds_doc, "load", lambda path: _indexed())
    out = tmp_path / "out"

    assert _run(_script(tmp_path, EDIT), "--output", out, source) == batch.EXIT_FAILED
    assert dds_doc.CANNOT_WRITE in capsys.readouterr().err


def test_an_svg_is_read_at_its_declared_size(tmp_path, inputs, capsys):
    """Batch passes no size, so a drawing renders at the size it declares."""
    source = inputs / "a.svg"
    source.write_text('<svg xmlns="http://www.w3.org/2000/svg" width="30" height="10"/>')
    script = _script(
        tmp_path, "print('size', daub.document.size.w, daub.document.size.h)\n"
    )

    assert _run(script, source) == batch.EXIT_OK
    assert "size 30 10" in capsys.readouterr().out


# ----------------------------------------------------------------------
# Doom lumps
# ----------------------------------------------------------------------
def _lump_palette_file(tmp_path: Path) -> tuple[Path, np.ndarray]:
    rgb = np.zeros((256, 3), dtype=np.uint8)
    rgb[:, 0] = np.arange(256)
    rgb[:, 1] = 255 - np.arange(256)
    rgb[:, 2] = 77
    path = tmp_path / "game.pal"
    path.write_bytes(rgb.tobytes())
    return path, rgb


def _lump(directory: Path) -> Path:
    document = _indexed(n=256)
    # A gap in the picture, which opens on whichever index is transparent.
    document.layers[0].pixels[1, 1] = TRANSPARENT
    path = directory / "sprite.lmp"
    formats.save_any(document, path)
    return path


PRINT_PALETTE = """
import json
palette = daub.document.palette
print(json.dumps({
    "rgb": palette.entries[:, :3].tolist(),
    "alphas": [int(a) for a in palette.alphas],
    "gap": int(daub.document.layers[0].pixels[1, 1]),
}))
with daub.edit_pixels() as pixels:
    pixels[0, 0] = 3
"""


def test_a_lump_takes_the_palette_given_on_the_command_line(tmp_path, inputs, capsys):
    """Control: drop the `--transparent-index` load option."""
    lump = _lump(inputs)
    palette, rgb = _lump_palette_file(tmp_path)
    out = tmp_path / "out"

    code = _run(
        _script(tmp_path, PRINT_PALETTE),
        "--output", out, "--palette", palette, "--transparent-index", TRANSPARENT, lump,
    )
    assert code == batch.EXIT_OK
    captured = capsys.readouterr()
    seen = json.loads(captured.out)
    np.testing.assert_array_equal(np.array(seen["rgb"]), rgb)
    assert seen["alphas"][TRANSPARENT] == 0 and seen["alphas"][247] == 255
    assert seen["gap"] == TRANSPARENT
    assert "grey ramp" not in captured.err
    saved = formats.load_any(out / "sprite.lmp", transparent_index=TRANSPARENT)
    assert saved.layers[0].pixels[0, 0] == 3


def test_a_lump_without_a_palette_says_it_is_on_the_grey_ramp(tmp_path, inputs, capsys):
    lump = _lump(inputs)
    assert _run(_script(tmp_path, PRINT_PALETTE), lump) == batch.EXIT_OK
    captured = capsys.readouterr()
    assert "sprite.lmp: opened on a placeholder grey ramp" in captured.err
    _, rgb = _lump_palette_file(tmp_path)
    seen = json.loads(captured.out)
    assert not np.array_equal(np.array(seen["rgb"]), rgb)
    # The codec's own default, never a preference.
    assert seen["alphas"][247] == 0 and seen["gap"] == 247


# ----------------------------------------------------------------------
# Usage errors: exit 2, nothing written
# ----------------------------------------------------------------------
def test_an_unreadable_script_is_a_usage_error(tmp_path, inputs):
    source = _image(inputs, "a.png")
    before = _listing(inputs)
    assert _run(tmp_path / "missing.py", "--in-place", source) == batch.EXIT_USAGE
    assert _listing(inputs) == before


def test_output_and_in_place_together_are_a_usage_error(tmp_path, inputs, capsys):
    source = _image(inputs, "a.png")
    before = _listing(inputs)
    out = tmp_path / "out"
    assert _run(_script(tmp_path, EDIT), "--output", out, "--in-place", source) == batch.EXIT_USAGE
    assert _listing(inputs) == before
    assert not out.exists()
    assert "not allowed with" in capsys.readouterr().err


def test_two_inputs_with_one_name_are_refused_up_front(tmp_path, inputs):
    first = _image(inputs, "a.png")
    (inputs / "sub").mkdir()
    second = _image(inputs / "sub", "a.png")
    out = tmp_path / "out"
    assert _run(_script(tmp_path, EDIT), "--output", out, first, second) == batch.EXIT_USAGE
    assert not out.exists()


def test_the_no_addons_flag_refuses_the_run(tmp_path, inputs, capsys):
    source = _image(inputs, "a.png")
    before = _listing(inputs)
    assert _run(_script(tmp_path, EDIT), "--no-addons", "--in-place", source) == batch.EXIT_USAGE
    assert _listing(inputs) == before
    assert "--no-addons" in capsys.readouterr().err


@pytest.mark.parametrize("flag", ["--no-addon", "--no"])
def test_an_abbreviation_of_no_addons_is_not_taken_for_it(tmp_path, inputs, flag):
    """Two guards, either enough alone. Control: allow abbreviations and
    refuse on `disabled_by(argv)` only."""
    source = _image(inputs, "a.png")
    before = _listing(inputs)
    assert _run(_script(tmp_path, EDIT), flag, "--in-place", source) == batch.EXIT_USAGE
    assert _listing(inputs) == before


def test_one_file_named_twice_in_place_is_refused(tmp_path, inputs):
    source = _image(inputs, "a.png")
    before = _listing(inputs)
    twice = inputs / "." / "a.png"
    assert _run(_script(tmp_path, EDIT), "--in-place", source, twice) == batch.EXIT_USAGE
    assert _listing(inputs) == before


def test_a_flag_may_sit_between_file_names(tmp_path, inputs):
    a = _image(inputs, "a.png")
    b = _image(inputs, "b.png")
    out = tmp_path / "out"
    assert _run(_script(tmp_path, EDIT), a, "--output", out, b) == batch.EXIT_OK
    assert sorted(path.name for path in out.iterdir()) == ["a.png", "b.png"]


def test_an_unreadable_palette_creates_no_output_folder(tmp_path, inputs):
    source = _image(inputs, "a.png")
    out = tmp_path / "out"
    code = _run(
        _script(tmp_path, EDIT), "--output", out, "--palette", tmp_path / "nope.pal", source
    )
    assert code == batch.EXIT_USAGE
    assert not out.exists()


def test_the_no_addons_variable_refuses_the_run(tmp_path, inputs, monkeypatch):
    source = _image(inputs, "a.png")
    before = _listing(inputs)
    monkeypatch.setenv("DAUBED_NO_ADDONS", "1")
    assert _run(_script(tmp_path, EDIT), "--in-place", source) == batch.EXIT_USAGE
    assert _listing(inputs) == before


def test_a_transparent_index_outside_the_palette_is_a_usage_error(tmp_path, inputs):
    source = _image(inputs, "a.png")
    assert _run(_script(tmp_path, EDIT), "--transparent-index", 256, source) == batch.EXIT_USAGE


# ----------------------------------------------------------------------
# Streams and the operation set
# ----------------------------------------------------------------------
def test_script_output_goes_to_stdout_and_the_report_to_stderr(tmp_path, inputs, capsys):
    source = _image(inputs, "a.png")
    assert _run(_script(tmp_path, 'print("x")\n'), source) == batch.EXIT_OK
    captured = capsys.readouterr()
    assert captured.out == "x\n"
    assert "a.png: " in captured.err and "x" not in captured.err.replace("fix", "")


def test_an_addon_operation_is_not_available(tmp_path, inputs, monkeypatch, capsys):
    """Control: call `load_addons` in `batch.main`."""
    addon_dir = tmp_path / "addons"
    addon_dir.mkdir()
    (addon_dir / "negate.json").write_text(
        json.dumps(
            {
                "name": "batch_probe_negate",
                "title": "Batch Probe",
                "status_tip": "A probe.",
                "kind": "lut",
                "points": [[0, 255], [255, 0]],
            }
        )
    )
    monkeypatch.setenv("DAUBED_ADDON_PATH", str(addon_dir))
    source = _image(inputs, "a.png")
    script = _script(tmp_path, 'daub.run_operation("batch_probe_negate")\n')

    assert _run(script, source) == batch.EXIT_FAILED
    assert "no operation called 'batch_probe_negate'" in capsys.readouterr().err
