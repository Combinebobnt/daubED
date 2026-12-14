"""`core/text_render.py`: font scanning and glyph rasterisation, headless.

Every render test below uses `BUILTIN_FACE`, Pillow's own embedded font, so
none of it depends on what is installed on the machine running the suite.
The font-scan tests are the ones that would, so they point `font_index` at a
synthetic directory instead.
"""

from __future__ import annotations

import functools

import numpy as np
import pytest

from daubed.core import text_render
from daubed.core.geometry import Point
from daubed.core.text_render import BUILTIN_FACE, face_for, render


@pytest.fixture(autouse=True)
def _clear_font_cache():
    """`font_index` is process-cached; each test starts from a clean scan so
    one test's monkeypatched directories cannot leak into the next."""
    text_render.font_index.cache_clear()
    yield
    text_render.font_index.cache_clear()


def test_builtin_face_is_the_empty_family_sentinel():
    assert BUILTIN_FACE.family == ""
    assert BUILTIN_FACE.path == ""


def test_font_index_always_starts_with_the_builtin_face():
    assert text_render.font_index()[0] == BUILTIN_FACE


def test_families_always_starts_with_the_empty_sentinel():
    assert text_render.families()[0] == ""


def test_families_are_sorted_case_insensitively_after_the_builtin_font(monkeypatch):
    """Scan order put DejaVu Sans near row 283 of 538, out of type-ahead's
    reach. Revert: return the families in scan order."""
    scanned = ["Zeta", "alpha", "Beta", "Alpha", "beta", "Zeta", "Gamma"]
    faces = (BUILTIN_FACE,) + tuple(
        text_render.FontFace(family=name, style="Regular", path=f"/fonts/{index}.ttf")
        for index, name in enumerate(scanned)
    )
    # Cached like the real one, since the autouse fixture's teardown clears it first.
    monkeypatch.setattr(text_render, "font_index", functools.lru_cache(lambda: faces))

    assert text_render.families() == ("", "Alpha", "alpha", "Beta", "beta", "Gamma", "Zeta")


def test_hard_mode_coverage_is_exactly_zero_or_one():
    coverage, _offset = render("Hi", BUILTIN_FACE, 16, rendering="hard")
    assert set(np.unique(coverage).tolist()) <= {0.0, 1.0}
    assert coverage.max() == 1.0


def test_antialiased_mode_has_values_strictly_between_zero_and_one():
    coverage, _offset = render("Hi", BUILTIN_FACE, 16, rendering="smooth")
    assert ((coverage > 0.0) & (coverage < 1.0)).any()


def test_hard_and_aa_renders_of_the_same_text_agree_on_shape():
    hard, hard_offset = render("Hi", BUILTIN_FACE, 16, rendering="hard")
    aa, aa_offset = render("Hi", BUILTIN_FACE, 16, rendering="smooth")
    assert hard.shape == aa.shape
    assert hard_offset == aa_offset


@pytest.mark.parametrize(("rendering", "fontmode"), [("hard", "1"), ("smooth", "L")])
def test_each_rendering_is_pillows_own_fontmode_byte_for_byte(rendering, fontmode):
    """Hard and Smooth are the renders Anti-alias off and on gave, so no
    stored image or test changes under the rename."""
    from PIL import Image, ImageDraw, ImageFont

    coverage, offset = render("Wg", BUILTIN_FACE, 16, rendering=rendering)
    font = ImageFont.load_default(size=16)
    image = Image.new("L", coverage.shape[::-1], 0)
    draw = ImageDraw.Draw(image)
    draw.fontmode = fontmode
    draw.text((-offset.x, -offset.y), "Wg", fill=255, font=font)
    assert np.array_equal(coverage, np.asarray(image, dtype=np.float32) / 255.0)


def test_an_unknown_rendering_is_refused():
    with pytest.raises(ValueError):
        render("Hi", BUILTIN_FACE, 16, rendering="crisp")


def test_multiline_text_is_taller_than_one_line():
    one_line, _ = render("Hi", BUILTIN_FACE, 16)
    two_lines, _ = render("Hi\nHi", BUILTIN_FACE, 16)
    assert two_lines.shape[0] > one_line.shape[0]
    assert two_lines.shape[1] == one_line.shape[1]


def test_line_spacing_widens_the_gap_between_lines():
    tight, _ = render("Hi\nHi", BUILTIN_FACE, 16, line_spacing=0)
    loose, _ = render("Hi\nHi", BUILTIN_FACE, 16, line_spacing=20)
    assert loose.shape[0] > tight.shape[0]


def test_alignment_changes_where_a_short_line_sits_in_a_wide_block():
    """A two-line block whose first line is much shorter than the second: at
    `align="left"` the short line's ink hugs the left edge, and at
    `align="right"` it hugs the right edge, of the block both share."""
    left, _ = render("I\nWWWWWW", BUILTIN_FACE, 16, align="left")
    right, _ = render("I\nWWWWWW", BUILTIN_FACE, 16, align="right")
    assert left.shape == right.shape

    top_row_left = left[: left.shape[0] // 2]
    top_row_right = right[: right.shape[0] // 2]
    left_ink_columns = np.where(top_row_left.any(axis=0))[0]
    right_ink_columns = np.where(top_row_right.any(axis=0))[0]
    assert left_ink_columns.min() < right_ink_columns.min()


def test_every_stored_align_choice_renders_multiline_text():
    """The tool stores `"centre"`, which Pillow rejects for multi-line text
    only, so this must use two lines. Revert: pass `align` through unmapped."""
    from daubed.tools.text import ALIGN_CHOICES

    failures = []
    for value, _label in ALIGN_CHOICES:
        try:
            render("ab\ncde", BUILTIN_FACE, 16, align=value)
        except ValueError as error:
            failures.append((value, str(error)))
    assert failures == []

    centre, centre_offset = render("I\nWWWWWW", BUILTIN_FACE, 16, align="centre")
    center, center_offset = render("I\nWWWWWW", BUILTIN_FACE, 16, align="center")
    left, _ = render("I\nWWWWWW", BUILTIN_FACE, 16, align="left")
    assert np.array_equal(centre, center)
    assert centre_offset == center_offset
    assert not np.array_equal(centre, left)


def test_empty_string_yields_an_empty_block_not_an_error():
    coverage, offset = render("", BUILTIN_FACE, 16)
    assert coverage.shape == (0, 0)
    assert offset == Point(0, 0)


def test_face_for_the_empty_sentinel_is_always_the_builtin_face():
    assert face_for("", bold=True, italic=True) is BUILTIN_FACE


def test_face_for_an_unknown_family_falls_back_to_builtin():
    assert face_for("Not A Real Font Family", bold=False, italic=False) is BUILTIN_FACE


# ----------------------------------------------------------------------
# Font-scan tests: synthetic directories, never the machine's real fonts.
# ----------------------------------------------------------------------


def _first_system_ttf() -> str | None:
    """One real `.ttf`/`.otf` path on this machine, or None.

    The point of these fixtures is a synthetic *directory*, not Pillow's
    ability to parse a hand-built font file, so copying one real file's
    bytes is the honest way to get something `ImageFont.truetype` will
    actually open.

    The first file Pillow opens, not the first on disk: a machine's first
    font can be one FreeType refuses at the default size (a colour emoji
    font holds one fixed bitmap size), which `font_index` rightly skips.
    """
    import os

    from PIL import ImageFont

    for directory in ("/usr/share/fonts", "/usr/local/share/fonts"):
        if not os.path.isdir(directory):
            continue
        for root, _dirs, filenames in os.walk(directory):
            for name in sorted(filenames):
                if not name.lower().endswith((".ttf", ".otf")):
                    continue
                path = os.path.join(root, name)
                try:
                    ImageFont.truetype(path).getname()
                except Exception:
                    continue
                return path
    return None


@pytest.fixture
def font_dir(tmp_path, monkeypatch):
    """A directory `font_index` scans instead of the real platform ones."""
    monkeypatch.setattr(text_render, "_FONT_DIRECTORIES", (str(tmp_path),))
    return tmp_path


def test_font_index_scans_a_real_font_from_a_synthetic_directory(font_dir):
    source = _first_system_ttf()
    if source is None:
        pytest.skip("no real .ttf/.otf on this machine to copy into the fixture")
    import shutil

    dest = font_dir / "sample.ttf"
    shutil.copy(source, dest)

    index = text_render.font_index()
    assert index[0] is BUILTIN_FACE
    assert len(index) == 2
    assert index[1].path == str(dest)


def test_a_font_file_that_fails_to_open_is_skipped_not_fatal(font_dir):
    broken = font_dir / "broken.ttf"
    broken.write_bytes(b"not a real font file")

    index = text_render.font_index()
    assert index == (BUILTIN_FACE,)


def test_a_file_with_a_font_extension_but_no_matching_font_is_ignored_quietly(font_dir):
    (font_dir / "notes.txt").write_text("not a font at all")
    assert text_render.font_index() == (BUILTIN_FACE,)


def test_has_bold_and_has_italic_read_real_style_names(font_dir):
    dest_regular = font_dir / "demo-regular.ttf"
    dest_bold = font_dir / "demo-bold.ttf"
    source = _first_system_ttf()
    if source is None:
        pytest.skip("no real .ttf/.otf on this machine to copy into the fixture")
    import shutil

    shutil.copy(source, dest_regular)
    shutil.copy(source, dest_bold)

    # Two copies of the same real font file report the same family/style
    # (`getname()` reads it from the font's own metadata, not the filename),
    # so this exercises the has_bold/has_italic plumbing against whatever
    # that family's own style happens to be rather than asserting a specific
    # weight exists on every machine the suite runs on.
    family = text_render.font_index()[1].family
    style = text_render.font_index()[1].style.lower()
    assert text_render.has_bold(family) == ("bold" in style)
    assert text_render.has_italic(family) == (
        "italic" in style or "oblique" in style
    )


def test_has_bold_is_false_for_the_empty_sentinel():
    assert text_render.has_bold("") is False
    assert text_render.has_italic("") is False


def test_has_bold_is_false_for_an_unknown_family():
    assert text_render.has_bold("Not A Real Font Family") is False


# ----------------------------------------------------------------------
# Face choice: synthetic candidate lists, so the machine's fonts play no part.
# ----------------------------------------------------------------------


def _use_family(monkeypatch, name: str, styles: list[str]) -> None:
    """Make `styles` the only faces of `name`, in the order a scan found them.

    Patches `_candidates` rather than `font_index`, whose cache the autouse
    fixture above clears after the patch would already be undone.
    """
    faces = tuple(
        text_render.FontFace(family=name, style=style, path=f"/fonts/{name}/{style}.ttf")
        for style in styles
    )
    monkeypatch.setattr(
        text_render, "_candidates", lambda family: faces if family == name else ()
    )


#: DejaVu Sans as a real scan lists it: the condensed bold oblique file comes
#: first, and the plain upright face is named "Book", not "Regular".
_DEJAVU_SANS = [
    "Condensed Bold Oblique",
    "Bold Oblique",
    "Condensed",
    "Condensed Bold",
    "Oblique",
    "Condensed Oblique",
    "Book",
    "ExtraLight",
    "Bold",
]


@pytest.mark.parametrize(
    "bold, italic, expected",
    [
        (False, False, "Book"),
        (True, False, "Bold"),
        (False, True, "Oblique"),
        (True, True, "Bold Oblique"),
    ],
    ids=["regular", "bold", "italic", "bold-italic"],
)
def test_face_for_picks_the_normal_width_face_of_a_dejavu_shaped_family(
    monkeypatch, bold, italic, expected
):
    _use_family(monkeypatch, "DejaVu Sans", _DEJAVU_SANS)
    assert face_for("DejaVu Sans", bold=bold, italic=italic).style == expected


def test_a_bold_request_rejects_a_slanted_face_when_no_style_is_named_bold(monkeypatch):
    """Without a face spelled exactly "Bold", the first face merely containing
    "bold" is the condensed oblique one; an upright request must not get it."""
    styles = ["Condensed Bold Oblique", "Bold Oblique", "Condensed Bold", "Book"]
    _use_family(monkeypatch, "Demo", styles)
    assert face_for("Demo", bold=True, italic=False).style == "Condensed Bold"


def test_a_family_with_unspaced_style_names_still_finds_its_upright_face(monkeypatch):
    """Some families run the words together ("MediumOblique") and name their
    plain face "Medium", which must not lose to a slanted file scanned first."""
    styles = ["MediumOblique", "Medium", "BoldOblique", "Bold"]
    _use_family(monkeypatch, "Demo", styles)
    assert face_for("Demo", bold=False, italic=False).style == "Medium"
    assert face_for("Demo", bold=False, italic=True).style == "MediumOblique"
    assert face_for("Demo", bold=True, italic=True).style == "BoldOblique"


def test_bold_alone_falls_back_to_the_bold_slanted_face_before_the_plain_one(
    monkeypatch,
):
    """`has_bold` says yes for a family whose only bold file is slanted, so
    ticking Bold must draw bold. Revert: drop that fallback, and it is Book."""
    _use_family(monkeypatch, "Demo", ["Book", "Bold Oblique"])
    assert face_for("Demo", bold=True, italic=False).style == "Bold Oblique"


def test_italic_alone_falls_back_to_the_bold_slanted_face_before_the_plain_one(
    monkeypatch,
):
    """The same for the slant. Revert: drop that fallback, and it is Book."""
    _use_family(monkeypatch, "Demo", ["Book", "Bold Italic"])
    assert face_for("Demo", bold=False, italic=True).style == "Bold Italic"


def test_bold_and_italic_with_no_bold_italic_face_still_fall_to_plain(monkeypatch):
    _use_family(monkeypatch, "Demo", ["Book", "Bold", "Italic"])
    assert face_for("Demo", bold=True, italic=True).style == "Book"


# ----------------------------------------------------------------------
# Wrapping to a width
# ----------------------------------------------------------------------

_WRAP_WORDS = ("a", "Hi", "sprite", "WWW", "il", "Hello", "there", "x", "imp")
_WRAP_WIDTHS = (1, 10, 25, 40, 80, 200)


def _wrap_texts():
    """Texts with single and run spaces, hard newlines, and leading and
    trailing spaces, from a fixed seed."""
    rng = np.random.default_rng(522)
    texts = ["Hello there", "Hello there ", "  Hello there", "a  b c", "Hello\nthere you"]
    for _ in range(40):
        parts = []
        for _ in range(int(rng.integers(1, 7))):
            parts.append(str(rng.choice(_WRAP_WORDS)))
            parts.append(str(rng.choice([" ", " ", "  ", "   ", "\n"])))
        if rng.random() < 0.3:
            parts.insert(0, " ")
        texts.append("".join(parts[:-1] if rng.random() < 0.5 else parts))
    return texts


def _advance(text: str, size: int = 16, letter_spacing: int = 0) -> float:
    font = text_render._load_font(BUILTIN_FACE, size)
    return text_render._advance(font, text, letter_spacing)


def _one_word(line: str) -> bool:
    return " " not in line.strip(" ")


@pytest.mark.parametrize("letter_spacing", [0, 3])
def test_wrapping_keeps_the_length_and_only_ever_turns_a_space_into_a_newline(letter_spacing):
    """So a caret index means the same character before and after."""
    for text in _wrap_texts():
        for width in _WRAP_WIDTHS:
            wrapped = text_render.wrap(
                text, BUILTIN_FACE, 16, width, letter_spacing=letter_spacing
            )
            assert len(wrapped) == len(text), (text, width)
            for before, after in zip(text, wrapped):
                assert before == after or (before, after) == (" ", "\n"), (text, width)


@pytest.mark.parametrize("letter_spacing", [0, 3])
def test_every_wrapped_line_fits_unless_it_is_one_word(letter_spacing):
    for text in _wrap_texts():
        for width in _WRAP_WIDTHS:
            wrapped = text_render.wrap(
                text, BUILTIN_FACE, 16, width, letter_spacing=letter_spacing
            )
            for line in wrapped.split("\n"):
                fits = _advance(line.rstrip(" "), letter_spacing=letter_spacing) <= width
                assert fits or _one_word(line), (text, width, line)


def test_wrapping_is_greedy_each_break_is_needed():
    """At every soft break, the line through the next word would not have fit."""
    for text in _wrap_texts():
        for width in _WRAP_WIDTHS:
            wrapped = text_render.wrap(text, BUILTIN_FACE, 16, width)
            start = 0
            for index, (before, after) in enumerate(zip(text, wrapped)):
                if after != "\n":
                    continue
                if before == " ":
                    following = text[index + 1 :].split("\n")[0].split(" ")[0]
                    through = text[start:index] + " " + following
                    assert _advance(through) > width, (text, width, through)
                start = index + 1


def test_hard_newlines_are_kept_where_they_were():
    for text in _wrap_texts():
        for width in _WRAP_WIDTHS:
            wrapped = text_render.wrap(text, BUILTIN_FACE, 16, width)
            assert [i for i, ch in enumerate(text) if ch == "\n"] == [
                i for i, ch in enumerate(wrapped) if ch == "\n" and text[i] == "\n"
            ]


def test_a_trailing_space_never_breaks():
    assert text_render.wrap("Hello ", BUILTIN_FACE, 16, 1) == "Hello "
    assert text_render.wrap("Hello there ", BUILTIN_FACE, 16, 1) == "Hello\nthere "
    assert text_render.wrap("Hello  there", BUILTIN_FACE, 16, 1) == "Hello \nthere"


def test_a_line_that_fits_exactly_is_not_broken():
    """Revert: compare with `>=`; the exact fit breaks."""
    width = _advance("Hello there")
    assert text_render.wrap("Hello there", BUILTIN_FACE, 16, width) == "Hello there"
    assert text_render.wrap("Hello there", BUILTIN_FACE, 16, width - 0.5) == "Hello\nthere"


def test_wrapping_counts_letter_spacing():
    width = _advance("Hello there")
    assert text_render.wrap("Hello there", BUILTIN_FACE, 16, width) == "Hello there"
    spaced = text_render.wrap("Hello there", BUILTIN_FACE, 16, width, letter_spacing=2)
    assert spaced == "Hello\nthere"
