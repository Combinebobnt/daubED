"""Theme files: what is refused whole, what is skipped and reported, and that
a save leaves nothing behind. Filling the gaps is `test_themes.py`'s."""

import builtins
import json
import stat

import pytest

from daubed import preset_store, theme_store
from daubed.theme_store import ThemeError
from tests.platform_env import DATA_VAR, HOME_VAR

WINDOW = {"window": "#353535"}


def _write(path, **fields):
    data = {"format": theme_store.FORMAT, "version": theme_store.VERSION, "colours": WINDOW}
    data.update(fields)
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


@pytest.fixture
def file(tmp_path):
    return tmp_path / "blue-fire.json"


def test_the_root_honours_the_env_override_and_otherwise_sits_in_user_data(tmp_path):
    assert theme_store.theme_root({theme_store.ENV_THEME_PATH: str(tmp_path)}) == tmp_path
    fallback = theme_store.theme_root({HOME_VAR: str(tmp_path), DATA_VAR: str(tmp_path)})
    assert fallback.name == "themes"


@pytest.mark.parametrize(
    ("body", "needle"),
    (
        (b"\xff\xfe not text", "UTF-8"),
        (b"{ not json", "JSON"),
        (b"[1, 2]", "object"),
        (b'{"format": "something else", "version": 1}', "format"),
        (b'{"version": 1}', "format"),
        (b'{"format": "daubED theme", "version": 2}', "version"),
        (b'{"format": "daubED theme", "version": true}', "version"),
        (b'{"format": "daubED theme"}', "version"),
        (b'{"format": "daubED theme", "version": 1}', "colours"),
        (b'{"format": "daubED theme", "version": 1, "colours": []}', "colours"),
        (b'{"format": "daubED theme", "version": 1, "colours": {}}', "window"),
        (b'{"format": "daubED theme", "version": 1, "colours": {"window": 3}}', "window"),
        (b"[" * 20_000 + b"]" * 20_000, "JSON"),
        (b'{"format": "daubED theme", "version": ' + b"9" * 5000 + b"}", "JSON"),
    ),
    ids=(
        "not-utf8", "not-json", "not-object", "wrong-format", "no-format", "wrong-version",
        "bool-version", "no-version", "no-colours", "colours-not-object", "no-window",
        "bad-window", "deep-nesting", "over-long-integer",
    ),
)
def test_a_file_that_is_not_a_theme_is_refused_whole(file, body, needle):
    file.write_bytes(body)
    with pytest.raises(ThemeError, match=needle):
        theme_store.read(file)


def test_a_preset_file_is_refused_by_name(file):
    file.write_text(
        json.dumps(
            {
                "format": preset_store.FORMAT,
                "version": preset_store.VERSION,
                "operation": "gradient_map",
                "name": "Blue Fire",
                "values": {},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ThemeError, match=preset_store.FORMAT):
        theme_store.read(file)


def test_the_size_is_checked_before_any_byte_is_read(file, monkeypatch):
    file.write_bytes(b" " * (theme_store.MAX_FILE_BYTES + 1))

    def refuse(*_args, **_kwargs):
        raise AssertionError("opened a file over the cap")

    monkeypatch.setattr(builtins, "open", refuse)
    with pytest.raises(ThemeError, match="KiB"):
        theme_store.read(file)


def test_a_file_at_exactly_the_cap_loads(file):
    _write(file)
    padding = theme_store.MAX_FILE_BYTES - file.stat().st_size
    file.write_bytes(file.read_bytes() + b" " * padding)
    assert theme_store.read(file).colours == WINDOW


def test_a_directory_is_refused_rather_than_read(tmp_path):
    with pytest.raises(ThemeError, match="not a file"):
        theme_store.read(tmp_path)


def test_a_byte_order_mark_is_accepted(file):
    _write(file)
    file.write_bytes(b"\xef\xbb\xbf" + file.read_bytes())
    assert theme_store.read(file).colours == WINDOW


def test_a_whole_file_reads_back_lowercased(file):
    colours = {key: "#ABCDEF" for key in theme_store.COLOUR_KEYS}
    canvas = {key: "#123ABC" for key in theme_store.CANVAS_KEYS}
    _write(file, name="Blue Fire", colours=colours, canvas=canvas)
    theme = theme_store.read(file)
    assert theme.name == "Blue Fire"
    assert theme.stem == "blue-fire"
    assert theme.problems == ()
    assert set(theme.colours.values()) == {"#abcdef"}
    assert set(theme.canvas.values()) == {"#123abc"}


@pytest.mark.parametrize(
    ("fields", "problem", "colours", "canvas"),
    (
        ({"extra": 1}, "'extra'", WINDOW, {}),
        ({"colours": {**WINDOW, "surface": "#000000"}}, "'surface'", WINDOW, {}),
        ({"canvas": {"tint": "#000000"}}, "'tint'", WINDOW, {}),
        ({"colours": {**WINDOW, "text": "red"}}, "text: 'red'", WINDOW, {}),
        ({"colours": {**WINDOW, "text": "#fff"}}, "text: '#fff'", WINDOW, {}),
        ({"colours": {**WINDOW, "text": "#ffffff80"}}, "text:", WINDOW, {}),
        ({"colours": {**WINDOW, "text": "#ffffff\n"}}, "text:", WINDOW, {}),
        ({"colours": {**WINDOW, "text": 7}}, "text: 7", WINDOW, {}),
        ({"canvas": {"backdrop": "grey"}}, "backdrop: 'grey'", WINDOW, {}),
        ({"canvas": ["#000000"]}, "canvas:", WINDOW, {}),
    ),
    ids=(
        "unknown-top", "unknown-colour", "unknown-canvas", "word", "short-hex", "alpha",
        "trailing-newline", "number", "bad-canvas-colour", "canvas-not-object",
    ),
)
def test_what_cannot_be_used_is_skipped_and_reported(file, fields, problem, colours, canvas):
    _write(file, **fields)
    theme = theme_store.read(file)
    assert theme.colours == colours
    assert theme.canvas == canvas
    assert len(theme.problems) == 1
    assert problem in theme.problems[0]


@pytest.mark.parametrize(
    "name",
    ("", "   ", 7, "x" * (theme_store.MAX_NAME_LENGTH + 1), "two\nlines", "\ud800"),
    ids=("empty", "blank", "number", "over-long", "newline", "surrogate"),
)
def test_an_unusable_name_falls_back_to_the_stem_and_says_so(file, name):
    _write(file, name=name)
    theme = theme_store.read(file)
    assert theme.name == "blue-fire"
    assert len(theme.problems) == 1


def test_no_name_at_all_is_the_stem_with_nothing_to_report(file):
    _write(file)
    theme = theme_store.read(file)
    assert (theme.name, theme.problems) == ("blue-fire", ())


def test_the_stem_loses_the_export_suffix_when_it_stands_in_for_a_name(tmp_path):
    path = _write(tmp_path / f"Blue Fire{theme_store.EXPORT_SUFFIX}")
    assert theme_store.read(path).name == "Blue Fire"


def test_a_stem_that_cannot_name_a_theme_uses_the_fallback(tmp_path):
    zero_width_space = chr(0x200B)
    path = _write(tmp_path / f"{zero_width_space}.json")
    assert theme_store.read(path).name == theme_store.FALLBACK_NAME


def test_every_echoed_value_is_capped(file):
    long_value = "z" * 5000
    _write(
        file,
        name=long_value,
        colours={**WINDOW, "text": long_value, long_value: "#000000"},
        canvas=long_value,
        **{long_value: 1},
    )
    theme = theme_store.read(file)
    assert len(theme.problems) == 5
    for problem in theme.problems:
        assert long_value not in problem
        assert len(problem) < theme_store.MAX_ECHO_LENGTH * 3

    file.write_text(json.dumps({"format": long_value}), encoding="utf-8")
    with pytest.raises(ThemeError) as refused:
        theme_store.read(file)
    assert long_value not in str(refused.value)


def _theme(name="Blue Fire", colours=WINDOW, canvas=None):
    return theme_store.ThemeFile(
        name=name, stem="", path=None, colours=dict(colours), canvas=dict(canvas or {})
    )


def test_a_save_creates_the_folder_and_reads_back(tmp_path):
    root = tmp_path / "themes"
    saved = theme_store.save(_theme(), root, known=[])
    assert saved.path == root / "blue-fire.json"
    assert theme_store.read(saved.path).colours == WINDOW


def test_a_document_round_trips_through_to_and_from_document(tmp_path):
    """The object form a settings file embeds: what `to_document` writes,
    `from_document` reads back unchanged and with nothing to report."""
    theme = _theme(
        colours={"window": "#353535", "text": "#eeeeee"},
        canvas={"backdrop": "#101010"},
    )
    back = theme_store.from_document(
        theme_store.to_document(theme), origin_name="unused", path=tmp_path / "x.json"
    )
    assert (back.name, back.colours, back.canvas, back.problems) == (
        theme.name,
        theme.colours,
        theme.canvas,
        (),
    )


def test_a_save_writes_the_validated_values_never_the_users_bytes(tmp_path, file):
    _write(file, name="Blue Fire", extra="kept nowhere")
    root = tmp_path / "themes"
    saved = theme_store.save(theme_store.read(file), root, known=[])
    assert "kept nowhere" not in saved.path.read_text(encoding="utf-8")


def test_a_save_leaves_no_temp_and_no_owner_only_file(tmp_path):
    root = tmp_path / "themes"
    saved = theme_store.save(_theme(), root, known=[])
    assert [entry.name for entry in root.iterdir()] == ["blue-fire.json"]
    assert stat.S_IMODE(saved.path.stat().st_mode) != 0o600


def test_one_name_is_one_file(tmp_path):
    root = tmp_path / "themes"
    first = theme_store.save(_theme(), root, known=[])
    known = theme_store.load_all(root)[0]
    second = theme_store.save(_theme("BLUE fire", {"window": "#000000"}), root, known=known)
    assert second.path == first.path
    assert [entry.name for entry in root.iterdir()] == ["blue-fire.json"]
    assert theme_store.read(first.path).colours == {"window": "#000000"}


def test_a_different_name_with_the_same_slug_keeps_its_own_file(tmp_path):
    root = tmp_path / "themes"
    theme_store.save(_theme("Blue Fire"), root, known=[])
    known = theme_store.load_all(root)[0]
    second = theme_store.save(_theme("Blue, Fire"), root, known=known)
    assert second.path == root / "blue-fire-2.json"


def test_a_failure_is_listed_beside_the_themes_that_loaded(tmp_path):
    _write(tmp_path / "good.json", name="Zebra")
    _write(tmp_path / "also.json", name="apple")
    (tmp_path / "bad.json").write_text("{", encoding="utf-8")
    (tmp_path / ".hidden.json").write_text("{", encoding="utf-8")
    (tmp_path / "notes.txt").write_text("{", encoding="utf-8")
    themes, failures = theme_store.load_all(tmp_path)
    assert [theme.name for theme in themes] == ["apple", "Zebra"]
    assert [failure.name for failure in failures] == ["bad"]
    assert "JSON" in failures[0].reason


def test_a_missing_folder_is_no_themes_and_stays_missing(tmp_path):
    root = tmp_path / "themes"
    assert theme_store.load_all(root) == ([], [])
    assert not root.exists()


def test_a_folder_that_cannot_be_scanned_is_a_failure_not_a_crash(tmp_path, monkeypatch):
    def refuse(_path):
        raise PermissionError("no")

    monkeypatch.setattr(theme_store, "_candidates", refuse)
    themes, failures = theme_store.load_all(tmp_path)
    assert themes == []
    assert len(failures) == 1


def test_an_export_goes_to_exactly_the_path_given(tmp_path):
    path = tmp_path / "no-suffix-here"
    theme_store.write_export(path, "Blue Fire", WINDOW, {"backdrop": "#000000"})
    assert [entry.name for entry in tmp_path.iterdir()] == ["no-suffix-here"]
    theme = theme_store.read(path)
    assert (theme.name, theme.colours, theme.canvas) == (
        "Blue Fire", WINDOW, {"backdrop": "#000000"},
    )


def test_delete_says_whether_there_was_a_file(tmp_path):
    path = _write(tmp_path / "a.json")
    assert theme_store.delete(path) is True
    assert theme_store.delete(path) is False


def test_a_name_in_another_script_is_not_stored_under_a_macros_word(tmp_path):
    saved = theme_store.save(_theme("\u6697\u3044"), tmp_path / "themes", known=[])
    assert saved.path.name == "imported-theme.json"
    assert theme_store.slug("Blue Fire") == "blue-fire"
