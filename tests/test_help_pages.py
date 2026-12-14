"""Help Contents page discovery: `daubed/ui/help_pages.py`.

Qt-free, except the one test that actually renders a page in a
`QTextBrowser` to prove Markdown-to-plain-text is non-empty.
"""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import pytest

from daubed.io.formats import CODECS
from daubed.ops import OPERATION_REGISTRY
from daubed.tools import TOOL_REGISTRY
from daubed.ui.help_pages import (
    HelpPage,
    heading_slug,
    help_directory,
    image_references,
    load_pages,
    sections_of,
    title_of,
)

#: AGENTS.md's own regex for the private-citation ban, applied per page body
#: rather than only at push time via `git grep`. This file is named beside
#: `AGENTS.md` itself in that command's own exclusion list, for the same
#: reason: stating what is being checked for necessarily names it.
_PRIVATE_CITATION = re.compile(
    r"maintainer/|[A-Z0-9_]+_PLAN(\.md)?\b|[A-Z0-9_]+_SURVEY\b|TODO\.md"
    r"|[Tt]he TODO\b|[Tt]he plan\b|([Pp]hase|PHASE|[Ss]tage|STAGE)[ _-][0-9]"
)

_LINK = re.compile(r"\[[^\]]*\]\(([^)]+)\)")
_IMAGE_REFERENCE = re.compile(r"!\[[^\]]*\]\([^)]+\)")

#: Registry drift maps: every shipped operation, tool and codec must have a
#: help phrase, and each phrase must appear in some page. Keyed by the
#: registry's own keys, so a new entry fails the key-set test until it is
#: documented. Curated rather than generated, because neither a menu title
#: (`"Blur..."`) nor a `FORMAT_NAME` (`"daubED document"`) reads as prose.
_OPERATION_PHRASES: dict[str, str] = {
    "alpha_threshold": "**Alpha Threshold**",
    "apply_colormap": "**Apply Colormap**",
    "apply_translation": "**Apply Translation**",
    "channel_mixer": "**Channel Mixer**",
    "luma_alpha": "**Luma / Alpha**",
    "match_colours": "**Match Colours**",
    "shift_to_target": "**Shift to Target**",
    "auto_level": "**Auto Level**",
    "auto_level_midtones": "**Auto Level and Midtones**",
    "auto_contrast": "**Auto Contrast**",
    "black_and_white": "**Greyscale**",
    "black_and_white_mix": "**Greyscale Mix**",
    "brightness_contrast": "**Brightness / Contrast**",
    "color_balance": "**Color Balance**",
    "colorize": "**Colorize**",
    "colour_key": "**Colour to Transparency**",
    "colour_to_alpha": "**Colour to Alpha**",
    "remove_background": "**Remove Background**",
    "curves": "**Curves**",
    "exposure": "**Exposure**",
    "gradient_map": "**Gradient Map**",
    "hue_saturation": "**Hue / Saturation**",
    "invert": "**Invert Colours**",
    "levels": "**Levels**",
    "metallize": "**Metallize**",
    "posterize": "**Posterize**",
    "sepia": "**Sepia**",
    "set_alpha_max": "**Set All Alpha to Max**",
    "tint": "**Tint**",
    "shadows_highlights": "**Shadows/Highlights**",
    "threshold": "**Threshold**",
    "vibrance": "**Vibrance**",
    "white_balance": "**White Balance**",
    "vignette": "**Vignette**",
    "local_contrast": "**Local Contrast**",
    "noise": "**Add Noise**",
    "scatter": "**Scatter Colours**",
    "grid": "**Grid**",
    "checkerboard": "**Checkerboard**",
    "stripes": "**Stripes**",
    "maze": "**Maze**",
    "antialias": "**Anti-alias**",
    "bleed_edges": "**Bleed Edges**",
    "blur": "**Blur**",
    "box_blur": "**Box Blur**",
    "motion_blur": "**Motion Blur**",
    "radial_blur": "**Radial Blur**",
    "reduce_noise": "**Reduce Noise**",
    "zoom_blur": "**Zoom Blur**",
    "despeckle": "**Despeckle**",
    "simplify_regions": "**Simplify Regions**",
    "dither": "**Dither**",
    "median": "**Median**",
    "surface_blur": "**Surface Blur**",
    "clouds": "**Clouds**",
    "crystallize": "**Crystallize**",
    "drop_shadow": "**Drop Shadow**",
    "edge_detection": "**Edge Detection**",
    "emboss": "**Emboss**",
    "bevel": "**Bevel**",
    "extremes_gradient": "**Extremes Gradient**",
    "feather": "**Feather Alpha**",
    "frame_gradient_map": "**Gradient Map per Frame**",
    "frame_hue_shift": "**Hue Shift per Frame**",
    "frame_jitter": "**Frame Jitter**",
    "glow": "**Glow**",
    "seamless": "**Make Seamless**",
    "morphology": "**Morphology**",
    "oil_paint": "**Oil Paint**",
    "outline": "**Outline**",
    "pastel": "**Pastel**",
    "pixelate": "**Pixelate**",
    "polar_coordinates": "**Polar Coordinates**",
    "quantize": "**Quantize**",
    "sharpen": "**Sharpen**",
    "smart_fill": "**Smart Fill**",
    "normal_map": "**Normal Map**",
    "relight": "**Relight**",
    "dents": "**Dents**",
    "frosted_glass": "**Frosted Glass**",
    "panel_shift": "**Panel Shift**",
    "rgb_split": "**RGB Split**",
    "jitter": "**Jitter / Displacement**",
    "kaleidoscope": "**Kaleidoscope**",
    "perspective_3d": "**3D Perspective**",
    "sine_wave": "**Sine Wave**",
    "skew": "**Skew**",
    "swirl": "**Swirl**",
    "twist": "**Twist**",
    "vanishing_point": "**Vanishing Point**",
    "wobble": "**Wobble**",
}

#: The submenu headings on the Changing the Whole Image page, keyed by the
#: label a builtin operation's `category` shows. A new builtin submenu fails
#: the key-set test until the page has a section for it. Each phrase ends at
#: the line break, so `## Render` is not satisfied by `## Rendering`.
_CATEGORY_PHRASES: dict[str, str] = {
    "Alpha": "## Alpha\n",
    "Colour": "## Colour\n",
    "Tone": "## Tone\n",
    "Blur and Sharpen": "## Blur and Sharpen\n",
    "Distort": "## Distort\n",
    "Edges": "## Edges\n",
    "Noise": "## Noise\n",
    "Render": "## Render\n",
    "Stylize": "## Stylize\n",
    "Texture": "## Texture\n",
    "Animation": "## Animation\n",
}

#: The Tools page's table rows. The four selection tools share one row.
_TOOL_PHRASES: dict[str, str] = {
    "pencil": "| Pencil |",
    "brush": "| Brush |",
    "eraser": "| Eraser |",
    "fill": "| Fill |",
    "recolour": "| Recolour |",
    "shapes": "| Shapes |",
    "line": "| Line/Curve |",
    "text": "| Text |",
    "gradient": "| Gradient |",
    "eyedropper": "| Picker |",
    "clone": "| Clone Stamp |",
    "smudge": "| Smudge |",
    "effect_brush": "| Effect Brush |",
    "smart_fill_brush": "| Smart Fill Brush |",
    "liquify": "| Liquify |",
    "select": "| Select, Ellipse, Lasso, Wand |",
    "ellipse": "| Select, Ellipse, Lasso, Wand |",
    "lasso": "| Select, Ellipse, Lasso, Wand |",
    "wand": "| Select, Ellipse, Lasso, Wand |",
    "move": "| Move Selection |",
    "bounds": "| Move Selection Bounds |",
    "spray": "| Spray |",
    "pan": "| Pan |",
    "zoom": "| Zoom |",
}

#: Keyed by codec module, not extension: `CODECS` maps several extensions to
#: one module (JPEG, WebP, TIFF), and a format is documented once. Two modules
#: can share one section too, as GIF/APNG and ICO/CUR do.
_FORMAT_PHRASES: dict[str, str] = {
    "daubed.io.png_doc": "## PNG",
    "daubed.io.daub_doc": "## daubED's own format (`.daub`)",
    "daubed.io.bmp_doc": "## BMP",
    "daubed.io.jpeg_doc": "## JPEG",
    "daubed.io.tga_doc": "## TGA",
    "daubed.io.tiff_doc": "## TIFF",
    "daubed.io.pcx_doc": "## PCX",
    "daubed.io.gif_doc": "## GIF and Animated PNG",
    "daubed.io.apng_doc": "## GIF and Animated PNG",
    "daubed.io.webp_doc": "## WebP",
    "daubed.io.avif_doc": "## AVIF",
    "daubed.io.ora_doc": "## OpenRaster",
    "daubed.io.dds_doc": "## DDS",
    "daubed.io.svg_doc": "## SVG",
    "daubed.io.ico_doc": "## Windows icons and cursors",
    "daubed.io.cur_doc": "## Windows icons and cursors",
    "daubed.io.miptex_doc": "## Quake MIPTEX",
    "daubed.io.spr_doc": "## Quake sprite (`.spr`)",
    "daubed.io.art_doc": "## Build Engine tiles (`.art`)",
    "daubed.io.picture_doc": "A **picture** (`.lmp`)",
    "daubed.io.flat_doc": "A **flat** (`.flat`)",
}


def _missing_phrases(phrases: dict[str, str]) -> list[str]:
    bodies = [page.body for page in load_pages()]
    return [
        f"{key}: {phrase!r}"
        for key, phrase in phrases.items()
        if not any(phrase in body for body in bodies)
    ]


def test_every_registered_operation_has_a_help_phrase():
    assert set(_OPERATION_PHRASES) == set(OPERATION_REGISTRY.builtin_names())


def test_every_operation_phrase_appears_in_a_page():
    assert _missing_phrases(_OPERATION_PHRASES) == []


def test_new_distort_effects_are_documented_in_the_distort_section():
    page = next(page for page in load_pages() if page.slug == "09-changing-the-whole-image")
    _intro, sections = sections_of(page)
    distort = "".join(s.body for s in sections if s.slug.startswith("distort"))
    for name in (
        "dents",
        "frosted_glass",
        "kaleidoscope",
        "perspective_3d",
        "skew",
        "vanishing_point",
    ):
        assert _OPERATION_PHRASES[name] in distort


def test_render_patterns_are_documented_in_the_render_section():
    page = next(page for page in load_pages() if page.slug == "09-changing-the-whole-image")
    render = page.body.split("## Render\n", 1)[1].split("\n## ", 1)[0]
    for name in ("grid", "checkerboard", "stripes", "maze"):
        assert _OPERATION_PHRASES[name] in render


def test_every_builtin_category_has_a_help_phrase():
    builtin_categories = {
        OPERATION_REGISTRY.entries()[name].category
        for name in OPERATION_REGISTRY.builtin_names()
    }
    assert set(_CATEGORY_PHRASES) == builtin_categories - {""}


def test_every_category_phrase_appears_in_a_page():
    assert _missing_phrases(_CATEGORY_PHRASES) == []


def test_the_addons_page_documents_the_category_field():
    addons = next(page for page in load_pages() if page.slug == "10-addons")
    assert "`category`" in addons.body


def test_the_addons_page_documents_the_icon_field_and_its_limits():
    from daubed.core.icon_names import ADDON_ICON_MAX_BYTES, ADDON_ICON_MAX_SIDE

    addons = next(page for page in load_pages() if page.slug == "10-addons")
    assert "`icon`" in addons.body
    assert f"{ADDON_ICON_MAX_SIDE} by {ADDON_ICON_MAX_SIDE} pixels" in addons.body
    assert f"{ADDON_ICON_MAX_BYTES // (1024 * 1024)} MiB" in addons.body


def test_every_registered_tool_has_a_help_phrase():
    assert set(_TOOL_PHRASES) == set(TOOL_REGISTRY.builtin_names())


def test_every_tool_phrase_appears_in_a_page():
    assert _missing_phrases(_TOOL_PHRASES) == []


def test_the_pages_say_what_shift_does_to_the_fill_wand_and_recolour():
    """Where each tool is described, the Fill's Match beside its Shift, and
    the two places a global fill differs from a plain one under tiling: no
    copies, and no copy limit."""
    # Whitespace-collapsed, so reflowing the markdown cannot break the test.
    pages = {page.slug: " ".join(page.body.split()) for page in load_pages()}
    tools, selections = pages["02-tools"], pages["05-selections-and-moving"]
    for phrase in (
        "Global fills every matching pixel on the layer instead",
        "Hold the Shift key as you click for Global on that click only, whatever Match says.",
        "A Shift-click fill stays global through every such redraw.",
        "makes that one stroke Global whatever Flood says",
        "Shift makes a Wand click select every match in the layer",
        "the keyboard key, not the Tiling Settings field of the same name",
        "A global Fill makes no copies, so this limit does not apply to it",
    ):
        assert phrase in tools, phrase
    for phrase in (
        "Hold the Shift key as you click for Global on that one click",
        "`Ctrl+Shift` adds every match to the selection",
        "A Shift click stays Global through every redraw",
    ):
        assert phrase in selections, phrase


def test_the_pages_say_what_constrain_does_to_a_frame_corner_and_edge():
    """Constrain on a corner or an edge keeps the original aspect; an edge also
    resizes the other way, about the frame's middle."""
    pages = {page.slug: " ".join(page.body.split()) for page in load_pages()}
    selections = pages["05-selections-and-moving"]
    for phrase in (
        "dragging a corner to keep the original aspect ratio",
        "On an edge it keeps the original aspect ratio too",
        "resizing the frame the other way about its middle",
    ):
        assert phrase in selections, phrase


def test_every_codec_has_a_help_phrase():
    assert set(_FORMAT_PHRASES) == {module.__name__ for module in CODECS.values()}


def test_every_format_phrase_appears_in_a_page():
    assert _missing_phrases(_FORMAT_PHRASES) == []


def test_the_frozen_self_check_expects_every_shipped_page():
    """`packaging/entry_frozen.py` compares its page count exactly, and
    nothing else reads it, so a forgotten bump would only show in a frozen
    build's smoke run. Loaded by path: `packaging/` is not a package, and
    `packaging` is also a real PyPI distribution's import name."""
    path = Path(__file__).resolve().parent.parent / "packaging" / "entry_frozen.py"
    spec = importlib.util.spec_from_file_location("_daubed_entry_frozen", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module._HELP_PAGE_COUNT == len(load_pages())


def test_every_shipped_page_is_discovered():
    pages = load_pages()
    assert len(pages) >= 4
    assert all(isinstance(page, HelpPage) for page in pages)


def test_every_page_takes_its_title_from_its_first_heading():
    for page in load_pages():
        assert page.body.lstrip().startswith(f"# {page.title}")


def test_the_pages_come_back_in_filename_order():
    slugs = [page.slug for page in load_pages()]
    assert slugs == sorted(slugs)


def test_no_page_cites_a_private_planning_document():
    for page in load_pages():
        assert not _PRIVATE_CITATION.search(page.body), page.slug


def test_no_code_span_crosses_a_line_break():
    """`help_browser` styles single-line spans only; a wrapped one leaks its
    raw `<span>` markup into the page text."""
    for page in load_pages():
        for number, line in enumerate(page.body.splitlines(), 1):
            assert line.count("`") % 2 == 0, f"{page.slug}:{number}: {line}"


def test_no_heading_starts_with_a_code_span():
    """Qt drops the heading style from a heading whose first thing is a
    styled span, so it renders as a plain paragraph."""
    for page in load_pages():
        for line in page.body.splitlines():
            assert not re.match(r"#+ `", line), f"{page.slug}: {line}"


def test_every_internal_link_points_at_a_page_and_section_that_exist():
    """Image references are checked by the screenshot tests instead: `_LINK`
    also matches `![alt](images/x.png)` and would read `x` as a page."""
    pages = load_pages()
    sections = {page.slug: {s.slug for s in sections_of(page)[1]} for page in pages}
    for page in pages:
        for target in _LINK.findall(_IMAGE_REFERENCE.sub("", page.body)):
            if target.startswith(("http://", "https://")):
                continue
            path, _, fragment = target.partition("#")
            stem = path.rsplit("/", 1)[-1] or page.slug
            if stem.endswith(".md"):
                stem = stem[: -len(".md")]
            assert stem in sections, f"{page.slug} links to missing page {target!r}"
            if fragment:
                assert fragment in sections[stem], (
                    f"{page.slug} links to missing section {target!r}"
                )


def test_a_missing_help_directory_gives_a_page_rather_than_raising(monkeypatch, tmp_path):
    monkeypatch.setattr(
        "daubed.ui.help_pages.help_directory", lambda: tmp_path / "does-not-exist"
    )
    pages = load_pages()
    assert len(pages) == 1
    assert "help" in pages[0].title.lower() or "help" in pages[0].body.lower()


def test_an_unreadable_page_is_reported_in_place_of_its_body(monkeypatch, tmp_path):
    good = tmp_path / "01-good.md"
    good.write_text("# Good\n\nFine.", encoding="utf-8")
    bad = tmp_path / "02-bad.md"
    bad.write_bytes(b"\xff\xfe\x00bad-encoding")

    monkeypatch.setattr("daubed.ui.help_pages.help_directory", lambda: tmp_path)
    pages = load_pages()

    assert [page.slug for page in pages] == ["01-good", "02-bad"]
    assert "could not be read" in pages[1].body


def test_title_of_falls_back_to_a_cleaned_filename_stem_with_no_heading():
    assert title_of("no heading here", "04-keyboard-and-preferences") == (
        "keyboard and preferences"
    )


def test_title_of_prefers_the_first_level_one_heading():
    assert title_of("intro\n# Real Title\nmore", "fallback") == "Real Title"


def test_heading_slugs_follow_githubs_slugger():
    for title, slug in (
        ("Tile painting", "tile-painting"),
        ("Hue / Saturation", "hue--saturation"),
        ("daubED's own format (`.daub`)", "daubeds-own-format-daub"),
        ("Size and tip", "size-and-tip"),
        ("Sprite-work defaults, not options", "sprite-work-defaults-not-options"),
        ("snake_case stays", "snake_case-stays"),
        ("Ünïcode letters", "ünïcode-letters"),
        ("Cafe\u0301 decomposed", "cafe\u0301-decomposed"),
    ):
        assert heading_slug(title) == slug, title


def test_a_repeated_heading_slug_is_numbered_across_every_level():
    body = (
        "# Colour\n\nIntro.\n\n## Colour\n\nA.\n\n### Tone\n\nB.\n\n"
        "## Tone\n\nC.\n\n## Colour\n\nD.\n"
    )
    _intro, sections = sections_of(HelpPage("p", "Colour", body))
    assert [s.slug for s in sections] == ["colour-1", "tone-1", "colour-2"]


def test_a_repeat_suffix_skips_a_slug_a_heading_already_took():
    """GitHub's slugger bumps until the slug is unused: `Foo`, `Foo`, `Foo 1`
    give `foo`, `foo-1`, `foo-1-1`, and a `### Foo 1` in between pushes the
    next `## Foo` to `foo-2`."""
    body = "# P\n\n## Foo\n\n## Foo\n\n## Foo 1\n"
    _intro, sections = sections_of(HelpPage("p", "P", body))
    assert [s.slug for s in sections] == ["foo", "foo-1", "foo-1-1"]
    body = "# P\n\n## Foo\n\n### Foo 1\n\n## Foo\n"
    _intro, sections = sections_of(HelpPage("p", "P", body))
    assert [s.slug for s in sections] == ["foo", "foo-2"]


def test_sections_split_at_level_two_only_and_round_trip():
    body = (
        "# Page\n\nIntro text.\n\n## First `code`\n\nOne.\n\n### Inner\n\nStill one.\n\n"
        "```\n## not a heading\n```\n\n## Second ##\n\nTwo.\n"
    )
    intro, sections = sections_of(HelpPage("p", "Page", body))
    assert intro == "# Page\n\nIntro text.\n\n"
    assert [(s.slug, s.title) for s in sections] == [
        ("first-code", "First code"),
        ("second", "Second"),
    ]
    assert sections[0].body.startswith("## First `code`\n")
    assert "### Inner" in sections[0].body and "## not a heading" in sections[0].body
    assert intro + "".join(s.body for s in sections) == body


def test_a_page_with_no_level_two_heading_has_no_sections():
    body = "# Page\n\nText.\n\n### Deep\n\nMore."
    assert sections_of(HelpPage("p", "Page", body)) == (body, ())


def test_every_shipped_page_splits_into_unique_sections_that_round_trip():
    for page in load_pages():
        intro, sections = sections_of(page)
        assert intro + "".join(s.body for s in sections) == page.body, page.slug
        slugs = [s.slug for s in sections]
        assert len(slugs) == len(set(slugs)), page.slug
        assert all(s.title for s in sections), page.slug


def test_image_references_list_alt_and_path_in_order():
    body = (
        "# P\n\n![The window](images/a.png)\n\n[a link](b.md) ![](images/b.png)\n\n"
        '![Titled](images/c.png "A title")\n\n```\n![Example](images/not-shipped.png)\n```\n'
    )
    assert image_references(HelpPage("p", "P", body)) == [
        ("The window", "images/a.png"),
        ("", "images/b.png"),
        ("Titled", "images/c.png"),
    ]


def test_a_heading_link_slugs_and_titles_by_its_text():
    _intro, [section] = sections_of(
        HelpPage("p", "P", "# P\n\n## See [Tools](02-tools.md)\n\nText.\n")
    )
    assert (section.slug, section.title) == ("see-tools", "See Tools")


def test_no_shipped_heading_carries_emphasis_or_link_markup():
    """GitHub slugs a heading's rendered text, so `**`, `_` emphasis or a link
    in one would give a forge anchor that differs from ours. Code spans are
    fine: their text is kept as written."""
    for page in load_pages():
        for line in page.body.splitlines():
            if not line.startswith("#"):
                continue
            prose = re.sub(r"`[^`]*`", "", line)
            assert not re.search(r"[*_\[]", prose), f"{page.slug}: {line}"


def test_help_directory_points_at_the_real_shipped_pages():
    """Not monkeypatched: the actual seam every other test overrides."""
    directory = help_directory()
    assert directory.name == "help"
    assert directory.is_dir()


def test_every_shipped_page_renders_in_the_browser(qapp):
    from daubed.ui.help_browser import HelpBrowserDialog

    dialog = HelpBrowserDialog(None)
    try:
        for page in load_pages():
            assert dialog.select_slug(page.slug)
            assert page.title in dialog._browser.toPlainText()
            for section in sections_of(page)[1]:
                assert dialog.select_section(page.slug, section.slug)
                text = dialog._browser.toPlainText()
                assert text.startswith(section.title), (page.slug, section.slug)
    finally:
        dialog.deleteLater()


def test_the_topics_column_fits_the_longest_shipped_title_uncrowded(qapp):
    """The eyes-on ask, decided 2026-09-07: the longest page title ("Indexed
    Images and Palettes") must not elide. Measured against the item's own
    text room with every page expanded (so the scrollbar is showing), not the
    viewport: a tree item loses its indent and expand arrow to the left, and
    the viewport comparison passed at the old 760-wide dialog's `[280, 480]`
    split while the title had 228px for the 231px it needs. Verified red at
    that geometry. Section titles may elide."""
    from PyQt5.QtGui import QFontMetrics
    from PyQt5.QtWidgets import QStyle

    from daubed.ui.help_browser import HelpBrowserDialog

    dialog = HelpBrowserDialog(None)
    try:
        dialog.show()
        dialog._topics.expandAll()
        qapp.processEvents()
        tree = dialog._topics
        metrics = QFontMetrics(tree.font())
        margin = tree.style().pixelMetric(QStyle.PM_FocusFrameHMargin, None, tree) + 1
        cramped = []
        for row in range(tree.topLevelItemCount()):
            item = tree.topLevelItem(row)
            room = tree.visualItemRect(item).width() - 2 * margin
            needed = metrics.horizontalAdvance(item.text(0))
            if needed >= room:
                cramped.append((item.text(0), needed, room))
        assert cramped == []
    finally:
        dialog.deleteLater()


def test_a_code_span_renders_with_a_distinct_monospace_style(qapp):
    """The eyes-on ask, decided 2026-09-07: Qt 5.15's
    `setMarkdown()` drops inline code spans entirely, no monospace font, no
    background, indistinguishable from plain prose. `_styled_markdown`
    pre-processes the source text into a raw `<span style="...">` that
    survives Qt's importer unchanged. Verified red-then-green against
    reverting `_on_topic_changed` to call `setMarkdown` on the page body
    directly."""
    from daubed.ui.help_browser import HelpBrowserDialog

    pages = (
        HelpPage(slug="a", title="Page A", body="# Page A\n\nUse `Ctrl+Z` to undo."),
    )
    dialog = HelpBrowserDialog(None, pages=pages)
    try:
        html_out = dialog._browser.toHtml()
        assert "Ctrl+Z" in html_out
        assert "monospace" in html_out
        assert "background-color" in html_out
    finally:
        dialog.deleteLater()


def test_a_code_spans_html_special_characters_are_escaped(qapp):
    """A real shipped span, `` `Image > Sprite Offsets...` ``, carries a
    literal `>` that would otherwise be read as markup once wrapped in a
    raw `<span>` tag."""
    from daubed.ui.help_browser import HelpBrowserDialog

    pages = (
        HelpPage(
            slug="a", title="Page A", body="# Page A\n\nOpen `Image > Offsets`."
        ),
    )
    dialog = HelpBrowserDialog(None, pages=pages)
    try:
        assert "Image > Offsets" in dialog._browser.toPlainText()
        assert "Image &gt; Offsets" in dialog._browser.toHtml()
    finally:
        dialog.deleteLater()


def test_a_code_spans_markdown_punctuation_renders_literally(qapp):
    """Qt still parses a raw `<span>`'s text as Markdown. Two tildes in one
    paragraph (two home-directory paths) struck through the text between
    them, and `__init__.py` rendered as a bold "init.py"."""
    from daubed.ui.help_browser import HelpBrowserDialog

    spans = ("~/.config", "~/Library/Application Support", "__init__.py", "a*b*c", "C:\\x")
    body = "# Page A\n\n" + ", ".join(f"`{span}`" for span in spans) + "."
    dialog = HelpBrowserDialog(None, pages=(HelpPage(slug="a", title="Page A", body=body),))
    try:
        text = dialog._browser.toPlainText()
        for span in spans:
            assert span in text, span
        block = dialog._browser.document().begin()
        struck = []
        while block.isValid():
            fragments = block.begin()
            while not fragments.atEnd():
                fragment = fragments.fragment()
                if fragment.charFormat().fontStrikeOut():
                    struck.append(fragment.text())
                fragments += 1
            block = block.next()
        assert struck == []
    finally:
        dialog.deleteLater()


def test_no_shipped_page_renders_struck_through_and_its_paths_render_literally(qapp):
    """The synthetic test above over the real pages: the crash-folder paths
    on 01 and the addon folder bullets on 10 each put two `~` in one
    paragraph, and 10 names `__init__.py`. 11's scripts folder paragraph
    has two `~` too, and its `__name__` guard and example need `_` and `[`
    kept literal."""
    from daubed.ui.help_browser import HelpBrowserDialog

    literals = {
        "01-getting-started": ("~/.config", "~/Library/Application Support"),
        "10-addons": ("~/.local/share/daubED/addons", "__init__.py"),
        "11-scripts": (
            "~/.local/share/daubED/scripts",
            "~/Library/Application Support/daubED/scripts",
            'if __name__ == "__main__":',
            "pixels[pixels == old] = new",
            "--run-script fix.py --output out a.png b.png",
        ),
    }
    dialog = HelpBrowserDialog(None)
    try:
        for page in dialog._pages:
            views = [None] + [section.slug for section in sections_of(page)[1]]
            text = ""
            for view in views:
                if view is None:
                    assert dialog.select_slug(page.slug)
                else:
                    assert dialog.select_section(page.slug, view)
                block = dialog._browser.document().begin()
                while block.isValid():
                    fragments = block.begin()
                    while not fragments.atEnd():
                        fragment = fragments.fragment()
                        assert not fragment.charFormat().fontStrikeOut(), (
                            f"{page.slug}#{view}: {fragment.text()!r}"
                        )
                        fragments += 1
                    block = block.next()
                text += dialog._browser.toPlainText() + "\n"
            for literal in literals.get(page.slug, ()):
                assert literal in text, f"{page.slug}: {literal}"
        assert set(literals) <= {page.slug for page in dialog._pages}
    finally:
        dialog.deleteLater()


def _section_holding(slug: str, source: str) -> str:
    """The slug of page `slug`'s `## ` section whose source holds `source`."""
    [page] = [page for page in load_pages() if page.slug == slug]
    holding = [s.slug for s in sections_of(page)[1] if source in s.body]
    assert len(holding) == 1, (slug, source, holding)
    return holding[0]


def _rendered_blocks(
    qapp, slug: str, section: str
) -> list[tuple[int, str, list[tuple[str, bool, bool]]]]:
    """Each block of a shipped page's section as the browser lays it out:
    heading level, plain text, and its runs as `(text, bold, monospace)`."""
    from PyQt5.QtGui import QFont

    from daubed.ui.help_browser import HelpBrowserDialog

    dialog = HelpBrowserDialog(None)
    try:
        assert dialog.select_section(slug, section)
        blocks = []
        block = dialog._browser.document().begin()
        while block.isValid():
            runs = []
            fragments = block.begin()
            while not fragments.atEnd():
                fragment = fragments.fragment()
                char = fragment.charFormat()
                bold = char.fontWeight() > QFont.Normal
                runs.append((fragment.text(), bold, char.fontFamily() == "monospace"))
                fragments += 1
            blocks.append((block.blockFormat().headingLevel(), block.text(), runs))
            block = block.next()
        return blocks
    finally:
        dialog.deleteLater()


def _browser_blocks(dialog, slug: str, section: str) -> list:
    """Select section `section` of shipped page `slug` and return its
    rendered text blocks."""
    assert dialog.select_section(slug, section), (slug, section)
    blocks = []
    block = dialog._browser.document().begin()
    while block.isValid():
        blocks.append(block)
        block = block.next()
    return blocks


def test_outlines_options_render_as_sub_bullets_under_its_entry(qapp):
    """Page 09's Outline entry nests one bullet per option group; the browser
    must show them one level in, not as siblings of the effects."""
    from daubed.ui.help_browser import HelpBrowserDialog

    dialog = HelpBrowserDialog(None)
    try:
        page = "09-changing-the-whole-image"
        blocks = _browser_blocks(dialog, page, _section_holding(page, "**Outline** adds a ring"))

        def indent_of(prefix):
            (block,) = [b for b in blocks if b.text().startswith(prefix)]
            assert block.textList() is not None, prefix
            return block.textList().format().indent()

        outer = indent_of("Outline adds a ring")
        for option in (
            "Shape from decides", "Position Outside", "Corners Square",
            "Colour One colour", "Fill interior fills",
        ):
            assert indent_of(option) == outer + 1, option
    finally:
        dialog.deleteLater()


def _section(blocks, level: int, title: str):
    """The blocks after the heading `title` at `level`, up to the next heading
    at that level or above."""
    start = blocks.index(next(b for b in blocks if b[0] == level and b[1] == title))
    section = []
    for block in blocks[start + 1 :]:
        if 0 < block[0] <= level:
            break
        section.append(block)
    return section


def test_the_flatten_paragraph_renders_as_its_own_block_with_its_markup_applied(qapp):
    """Layers and History's Flatten Image paragraph: one block of its own,
    the menu path bold, the shortcut monospace, and no Markdown left in it."""
    page = "06-layers-and-history"
    blocks = _rendered_blocks(qapp, page, _section_holding(page, "(`Ctrl+Shift+F`)"))
    [(level, text, runs)] = [b for b in blocks if "Ctrl+Shift+F" in b[1]]
    assert level == 0
    assert text.startswith("Image > Flatten Image (Ctrl+Shift+F) merges every layer")
    assert text.endswith("undo brings all of it back.")
    assert ("Image > Flatten Image", True, False) in runs
    assert ("Ctrl+Shift+F", False, True) in runs
    assert "*" not in text and "`" not in text


def test_both_merge_commands_share_a_rounding_warning_in_the_rendered_help(qapp):
    page = "06-layers-and-history"
    section = _section_holding(page, "**Merge Down** combines")
    blocks = _rendered_blocks(qapp, page, section)
    paragraphs = [text for level, text, _ in blocks if level == 0]
    [selected] = [
        text for text in paragraphs if text.startswith("Merge Selected Layers (")
    ]
    assert any(text.startswith("Merge Down combines") for text in paragraphs)
    [warning] = [text for text in paragraphs if text.startswith("Both merge commands")]
    assert "8-bit colour and alpha" in warning
    assert "Even Normal blends can shift slightly" in warning
    assert "would magnify the shift into a visible change" in warning
    assert "both commands refuse and name that layer or group" in warning
    assert "result could look different from what is on screen" not in selected


def test_the_whole_image_pages_submenu_sections_come_in_menu_order():
    """Each Adjustments submenu, then each Effects submenu, is a section of
    its own in the order the menus build them. A section too long for the
    size cap continues as `<label>, continued`, counted as the same one."""
    from daubed.ops import MENU_ADJUSTMENTS, MENU_EFFECTS, OPERATION_REGISTRY, menu_layout

    # Builtin submenus only, so a stub another test left registered cannot add one.
    builtins = set(OPERATION_REGISTRY.builtin_names())
    expected = []
    for menu in (MENU_ADJUSTMENTS, MENU_EFFECTS):
        submenus, _ = menu_layout(menu)
        expected += [label for label, names in submenus if builtins.intersection(names)]
    (page,) = [p for p in load_pages() if p.slug == "09-changing-the-whole-image"]
    found = []
    for section in sections_of(page)[1]:
        label = section.title.removesuffix(", continued")
        if label in expected and (not found or found[-1] != label):
            found.append(label)
    assert found == expected


#: No page's intro or `## ` section may grow past this many bytes of source,
#: so selecting any topic shows a screenful or two rather than a wall.
_SECTION_CAP = 8000


def test_no_section_is_over_the_size_cap():
    over = []
    for page in load_pages():
        intro, sections = sections_of(page)
        for name, body in (("intro", intro), *((s.slug, s.body) for s in sections)):
            if len(body.encode()) > _SECTION_CAP:
                over.append(f"{page.slug}#{name}: {len(body.encode())} bytes")
    assert over == []


def test_the_addons_pages_icons_section_renders_its_spans_and_emphasis(qapp):
    """Every code span in the source section comes out as one monospace run
    with its text intact (`__file__` included), every bold phrase bold, and
    no Markdown punctuation is left in the rendered text."""
    [page] = [page for page in load_pages() if page.slug == "10-addons"]
    source = page.body.split("\n## Icons\n", 1)[1].split("\n## ", 1)[0]
    spans = re.findall(r"`([^`\n]+)`", source)
    emphasis = [" ".join(b.split()) for b in re.findall(r"\*\*([^*]+)\*\*", source)]
    assert "icon = ADDON_ICON_PREFIX + str(Path(__file__).with_name(\"mine.png\"))" in spans

    section = _section(_rendered_blocks(qapp, "10-addons", "icons"), 2, "Icons")
    runs = [run for _level, _text, block_runs in section for run in block_runs]
    monospace = [text for text, _bold, mono in runs if mono]
    bold = [text for text, is_bold, _mono in runs if is_bold]
    assert sorted(monospace) == sorted(spans)
    assert sorted(bold) == sorted(emphasis)
    for _level, text, _runs in section:
        assert "**" not in text and "`" not in text


def test_the_frame_cache_paragraph_follows_the_playback_stop_list(qapp):
    """Page 06's Playback section: the frame-cache paragraph comes straight
    after "It stops when...", still inside Playback."""
    from daubed.ui.help_browser import HelpBrowserDialog

    dialog = HelpBrowserDialog(None)
    try:
        texts = [
            b.text()
            for b in _browser_blocks(
                dialog,
                "06-layers-and-history",
                _section_holding("06-layers-and-history", "It stops when"),
            )
            if b.text().strip()
        ]
        (stops,) = [i for i, t in enumerate(texts) if t.startswith("It stops when")]
        assert texts[stops + 1].startswith("Frame View keeps the frames it shows")
        heading = max(i for i, t in enumerate(texts[:stops]) if t == "Playback")
        assert all(t != "Undo history" for t in texts[heading:stops + 1])
    finally:
        dialog.deleteLater()


def test_a_cross_link_selects_the_linked_topic(qapp):
    from daubed.ui.help_browser import HelpBrowserDialog

    pages = (
        HelpPage(slug="a", title="Page A", body="# Page A\n\n[go](b.md)"),
        HelpPage(slug="b", title="Page B", body="# Page B\n\nHere."),
    )
    dialog = HelpBrowserDialog(None, pages=pages)
    try:
        from PyQt5.QtCore import QUrl

        dialog._on_anchor_clicked(QUrl("b.md"))
        assert dialog.current_location() == ("b", None)
    finally:
        dialog.deleteLater()


_TWO_PAGES = (
    HelpPage(
        "a",
        "Page A",
        "# Page A\n\nIntro A.\n\n## First\n\nOne text.\n\n### Inner\n\nStill one.\n\n"
        "## Second\n\nTwo text, see [first](#first) and [b's](b.md#only).\n",
    ),
    HelpPage("b", "Page B", "# Page B\n\nIntro B.\n\n## Only\n\nB text.\n"),
)


def _plain_blocks(dialog) -> list[str]:
    texts, block = [], dialog._browser.document().begin()
    while block.isValid():
        if block.text().strip():
            texts.append(block.text())
        block = block.next()
    return texts


def test_the_topic_tree_lists_each_pages_sections_in_order(qapp):
    from daubed.ui.help_browser import HelpBrowserDialog

    dialog = HelpBrowserDialog(None)
    try:
        tree = dialog._topics
        assert tree.topLevelItemCount() == len(dialog._pages)
        for row, page in enumerate(dialog._pages):
            item = tree.topLevelItem(row)
            assert item.text(0) == page.title
            children = [item.child(n).text(0) for n in range(item.childCount())]
            assert children == [s.title for s in sections_of(page)[1]], page.slug
    finally:
        dialog.deleteLater()


def test_a_section_shows_its_heading_first_and_nothing_of_the_next(qapp):
    from daubed.ui.help_browser import HelpBrowserDialog

    dialog = HelpBrowserDialog(None, pages=_TWO_PAGES)
    try:
        assert dialog.select_section("a", "first")
        texts = _plain_blocks(dialog)
        assert texts[0] == "First"
        assert "Still one." in texts
        assert not any("Two text" in t or "Intro A" in t for t in texts)
    finally:
        dialog.deleteLater()


def test_a_page_view_is_its_intro_and_a_list_of_its_sections(qapp):
    from daubed.ui.help_browser import IN_THIS_TOPIC, HelpBrowserDialog

    dialog = HelpBrowserDialog(None, pages=_TWO_PAGES)
    try:
        assert dialog.select_slug("a")
        assert _plain_blocks(dialog) == ["Page A", "Intro A.", IN_THIS_TOPIC, "First", "Second"]
        assert dialog._items[0].isExpanded()
        assert 'href="a.md#second"' in dialog._browser.toHtml()
    finally:
        dialog.deleteLater()


def test_a_fragment_link_selects_its_section(qapp):
    from PyQt5.QtCore import QUrl

    from daubed.ui.help_browser import HelpBrowserDialog

    dialog = HelpBrowserDialog(None, pages=_TWO_PAGES)
    try:
        dialog.select_section("a", "second")
        dialog._on_anchor_clicked(QUrl("b.md#only"))
        assert dialog.current_location() == ("b", "only")
        dialog.select_section("a", "second")
        dialog._on_anchor_clicked(QUrl("#first"))
        assert dialog.current_location() == ("a", "first")
        dialog._on_anchor_clicked(QUrl("b.md#no-such-section"))
        assert dialog.current_location() == ("b", None)
    finally:
        dialog.deleteLater()


def test_previous_and_next_walk_the_tree_across_a_page_boundary(qapp):
    from daubed.ui.help_browser import HelpBrowserDialog

    dialog = HelpBrowserDialog(None, pages=_TWO_PAGES)
    try:
        dialog.select_section("a", "second")
        html_out = dialog._browser.toHtml()
        assert _plain_blocks(dialog)[-1] == "Previous: First · Next: Page B"
        assert 'href="a.md#first"' in html_out and 'href="b.md"' in html_out
        dialog.select_section("b", "only")
        assert _plain_blocks(dialog)[-1] == "Previous: Page B"
    finally:
        dialog.deleteLater()


def test_every_shipped_sections_next_link_resolves_to_the_next_tree_item(qapp):
    from PyQt5.QtCore import QUrl

    from daubed.ui.help_browser import HelpBrowserDialog

    dialog = HelpBrowserDialog(None)
    try:
        order = dialog._order
        for position, item in enumerate(order[:-1]):
            if item.parent() is None:
                continue
            dialog._topics.setCurrentItem(item)
            [href] = re.findall(r'Next: <a href="([^"]+)"', dialog._browser.toHtml())
            dialog._on_anchor_clicked(QUrl(href))
            assert dialog._topics.currentItem() is order[position + 1], href
    finally:
        dialog.deleteLater()


def test_a_find_inside_a_section_lands_there(qapp):
    from daubed.ui.help_browser import HelpBrowserDialog

    pages = (
        HelpPage(
            "p",
            "P",
            "# P\n\nBlur is mentioned.\n\n## Soft\n\nNothing.\n\n## Blurs\n\n"
            "- **Blur** softens the image.\n",
        ),
    )
    dialog = HelpBrowserDialog(None, pages=pages)
    try:
        assert dialog.select_slug("p", find="Blur")
        assert dialog.current_location() == ("p", "blurs")
        cursor = dialog._browser.textCursor()
        assert cursor.selectedText() == "Blur"
        assert cursor.block().text() == "Blur softens the image."
    finally:
        dialog.deleteLater()


def _images(dialog) -> dict[str, tuple[str, float]]:
    """Each rendered image's `(name drawn, width)`, keyed by its source file."""
    from daubed.ui.help_browser import _SOURCE_PROPERTY

    images, block = {}, dialog._browser.document().begin()
    while block.isValid():
        fragments = block.begin()
        while not fragments.atEnd():
            char = fragments.fragment().charFormat()
            if char.isImageFormat():
                image = char.toImageFormat()
                source = image.stringProperty(_SOURCE_PROPERTY) or image.name()
                images[source] = (image.name(), image.width())
            fragments += 1
        block = block.next()
    return images


def _image_widths(dialog) -> dict[str, float]:
    return {source: width for source, (_name, width) in _images(dialog).items()}


@pytest.fixture
def image_help(monkeypatch, tmp_path):
    """A help directory holding one wide and one narrow image, the wide one
    alternating black and white columns so a scaled copy shows how it was
    scaled."""
    from PyQt5.QtGui import QColor, QImage

    (tmp_path / "images").mkdir()
    for name, width in (("wide", 900), ("narrow", 120)):
        image = QImage(width, 60, QImage.Format_RGB32)
        image.fill(QColor("white"))
        for x in range(0, width, 2):
            for y in range(60):
                image.setPixel(x, y, 0xFF000000)
        assert image.save(str(tmp_path / "images" / f"{name}.png"))
    monkeypatch.setattr("daubed.ui.help_pages.help_directory", lambda: tmp_path)
    body = (
        "# P\n\nIntro.\n\n## Pictures\n\n![Wide](images/wide.png)\n\n"
        "Caption.\n\n![Narrow](images/narrow.png)\n\n**Blur** is here.\n"
    )
    return (HelpPage("p", "P", body),)


def test_a_help_image_loads_from_the_help_directory(qapp, image_help):
    from PyQt5.QtCore import QUrl
    from PyQt5.QtGui import QImage, QPixmap, QTextDocument

    from daubed.ui.help_browser import HelpBrowserDialog

    dialog = HelpBrowserDialog(None, pages=image_help)
    try:
        dialog.select_section("p", "pictures")
        resource = dialog._browser.document().resource(
            QTextDocument.ImageResource, QUrl("images/narrow.png")
        )
        assert isinstance(resource, (QImage, QPixmap)) and resource.width() == 120
        assert set(_image_widths(dialog)) == {"images/wide.png", "images/narrow.png"}
    finally:
        dialog.deleteLater()


def test_a_wide_image_is_fitted_to_the_view_and_a_narrow_one_is_not(qapp, image_help):
    from daubed.ui.help_browser import HelpBrowserDialog

    dialog = HelpBrowserDialog(None, pages=image_help)
    try:
        dialog.show()
        qapp.processEvents()
        dialog.select_section("p", "pictures")
        viewport = dialog._browser.viewport().width()
        widths = _image_widths(dialog)
        assert 0 < widths["images/wide.png"] < viewport
        assert widths["images/narrow.png"] == 120
        dialog.resize(1700, 600)
        qapp.processEvents()
        assert dialog._browser.viewport().width() > 900
        assert _images(dialog)["images/wide.png"] == ("images/wide.png", 900)
    finally:
        dialog.deleteLater()


def test_the_viewport_being_shown_refits_like_a_resize(qapp):
    """On a dialog's first show under `xcb` the vertical scrollbar narrows the
    viewport before it is marked visible, so Qt sends it a Show and no second
    Resize; a watcher deaf to Show left the first view's image fitted too wide,
    with a horizontal scrollbar. `offscreen` never narrows it that way, so this
    pins the mechanism with a sent event rather than the geometry."""
    from PyQt5.QtCore import QEvent
    from PyQt5.QtGui import QShowEvent
    from PyQt5.QtWidgets import QApplication, QWidget

    from daubed.ui.help_browser import _ResizeWatcher

    calls = []
    widget = QWidget()
    try:
        widget.installEventFilter(_ResizeWatcher(widget, lambda: calls.append(1)))
        QApplication.sendEvent(widget, QShowEvent())
        assert calls == [1]
        QApplication.sendEvent(widget, QEvent(QEvent.Hide))
        assert calls == [1]
    finally:
        widget.deleteLater()


def test_a_fitted_image_is_a_smooth_scaled_copy(qapp, image_help):
    """The text engine draws a sized image nearest-neighbour, which left a
    window screenshot's text unreadable; the fitted copy averages instead,
    so one-pixel black and white columns come out grey, not black or white."""
    from PyQt5.QtCore import QUrl
    from PyQt5.QtGui import QImage, QPixmap, QTextDocument

    from daubed.ui.help_browser import HelpBrowserDialog

    dialog = HelpBrowserDialog(None, pages=image_help)
    try:
        dialog.show()
        qapp.processEvents()
        dialog.select_section("p", "pictures")
        name, width = _images(dialog)["images/wide.png"]
        assert name != "images/wide.png" and width < 900
        copy = dialog._browser.document().resource(QTextDocument.ImageResource, QUrl(name))
        if isinstance(copy, QPixmap):
            copy = copy.toImage()
        assert isinstance(copy, QImage) and copy.width() == width
        greys = {copy.pixelColor(x, 30).red() for x in range(5, copy.width() - 5)}
        assert all(40 < grey < 215 for grey in greys), sorted(greys)
    finally:
        dialog.deleteLater()


def test_a_find_below_a_fitted_image_stays_selected_and_visible(qapp, monkeypatch, tmp_path):
    """The image is taller than the view both before fitting (1200px) and
    after (about 650px), so a find that scrolled before the fit would leave
    its match hundreds of pixels off screen. Verified red with the fit
    moved to after the find (and the resize watcher off, since the
    scrollbar appearing during the render also fits)."""
    from PyQt5.QtGui import QColor, QImage

    from daubed.ui.help_browser import HelpBrowserDialog

    (tmp_path / "images").mkdir()
    tall = QImage(900, 1200, QImage.Format_RGB32)
    tall.fill(QColor("blue"))
    assert tall.save(str(tmp_path / "images" / "tall.png"))
    monkeypatch.setattr("daubed.ui.help_pages.help_directory", lambda: tmp_path)
    # Text after the match too, or the scrollbar's own clamp keeps it in view.
    filler = "".join(f"Filler line {n}.\n\n" for n in range(80))
    body = (
        "# P\n\nIntro.\n\n## Pictures\n\n![Tall](images/tall.png)\n\n**Blur** is here.\n\n"
        + filler
    )
    dialog = HelpBrowserDialog(None, pages=(HelpPage("p", "P", body),))
    try:
        dialog.show()
        qapp.processEvents()
        assert dialog.select_slug("p", find="Blur")
        qapp.processEvents()
        cursor = dialog._browser.textCursor()
        assert cursor.selectedText() == "Blur"
        rect = dialog._browser.cursorRect()
        assert dialog._browser.viewport().rect().contains(rect.center())
    finally:
        dialog.deleteLater()
