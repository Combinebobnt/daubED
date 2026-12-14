"""The help screenshots: `tools/help_screenshots.py`'s recipes, the files
they write under `daubed/help/images/`, and the pages that show them.

Every recipe's setup runs here under `offscreen`, which paints nothing worth
shipping but does build the same widgets, so a recipe that rots after a UI
rename fails the suite rather than the next regeneration.

Effect galleries are recomputed and compared with the shipped picture, every
Adjustments and Effects operation must be pictured or excused, and a
callout must mark a visible control inside its picture.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest

from daubed.ops import MENU_ADJUSTMENTS, MENU_EFFECTS, OPERATIONS
from daubed.ui.help_pages import image_references, load_pages, sections_of
from tools.help_screenshots import (
    CELL_SIZE,
    GALLERIES,
    GALLERY_EXCLUDED,
    IMAGES_DIR,
    MAX_CELLS,
    MAX_COLUMNS,
    RECIPES,
    Studio,
    addon_consent_prompt,
    cell_label,
    gallery_cell,
    gallery_cells,
    gallery_size,
)

#: Decided budgets, so a screenshot cannot quietly grow the package.
MAX_IMAGE_BYTES = 120 * 1024
MAX_DIRECTORY_BYTES = 3 * 1024 * 1024

_IMAGE_LINE = re.compile(r"^\s*!\[[^\]]*\]\(([^)\s]+)")
#: Emphasis, not the bold a paragraph about a command opens with.
_CAPTION = re.compile(r"^\s*\*[^*\s]")


def _shipped_files() -> set[str]:
    return {path.name for path in IMAGES_DIR.iterdir()}


def _references() -> list[tuple[str, str, str]]:
    """`(page slug, alt, path)` for every image every page shows."""
    return [
        (page.slug, alt, path)
        for page in load_pages()
        for alt, path in image_references(page)
    ]


@pytest.fixture
def no_message_box(monkeypatch):
    """Answer and record every `QMessageBox` a recipe reaches: an unpatched
    one aborts the offscreen run, and none of them should ask anything."""
    from PyQt5.QtWidgets import QMessageBox

    asked = []

    def record(*args, **kwargs):
        asked.append(args)
        return QMessageBox.Cancel

    for name in ("question", "warning", "information", "critical"):
        monkeypatch.setattr(QMessageBox, name, staticmethod(record))
    monkeypatch.setattr(QMessageBox, "exec_", lambda box: record(box.text()))
    yield asked
    assert asked == [], f"a recipe raised a message box: {asked}"


#: A recipe that shows a real `QMessageBox`, which Qt's offscreen platform
#: cannot do on Windows without crashing; `conftest.py` deselects it there.
_SHOWS_A_BOX = {addon_consent_prompt}


@pytest.mark.parametrize(
    "recipe",
    [
        pytest.param(recipe, marks=pytest.mark.real_message_box)
        if recipe.setup in _SHOWS_A_BOX
        else recipe
        for recipe in RECIPES
    ],
    ids=[recipe.name for recipe in RECIPES],
)
def test_every_recipe_builds_something_that_grabs(qapp, no_message_box, recipe):
    studio = Studio(qapp, settle_ms=0)
    try:
        shot = recipe.setup(studio)
        _check_callouts(shot)
        pixmap = shot.grab()
        assert not pixmap.isNull()
        assert pixmap.width() > 0 and pixmap.height() > 0
    finally:
        studio.dispose()


def _check_callouts(shot) -> None:
    """Numbered 1, 2, 3... and each on a widget that shows in the picture."""
    numbers = [number for _widget, number in shot.callouts]
    assert numbers == list(range(1, len(numbers) + 1))
    grabbed = shot.grabbed_rect()
    for widget, number in shot.callouts:
        assert widget.isVisible(), f"callout {number} marks a hidden widget"
        assert grabbed.contains(shot.callout_rect(widget)), (
            f"callout {number} marks a widget outside the picture"
        )


def test_recipe_names_are_unique():
    names = [recipe.name for recipe in RECIPES]
    assert len(names) == len(set(names))


def test_the_recipes_the_shipped_files_and_the_referenced_images_are_one_set():
    """No image without a recipe (so none is hand-made), none generated and
    left unshown, and none shown that did not ship."""
    recipes = {recipe.name for recipe in RECIPES}
    referenced = {Path(path).name for _slug, _alt, path in _references()}
    assert recipes == _shipped_files()
    assert referenced == recipes


def test_every_reference_points_into_the_images_directory():
    for slug, _alt, path in _references():
        assert path == f"images/{Path(path).name}", f"{slug}: {path}"


def test_every_image_is_shown_in_the_section_its_recipe_names():
    pages = {page.slug: page for page in load_pages()}
    for recipe in RECIPES:
        intro, sections = sections_of(pages[recipe.page])
        if recipe.section:
            (body,) = [s.body for s in sections if s.slug == recipe.section]
        else:
            body = intro
        where = f"{recipe.page}#{recipe.section}"
        assert f"(images/{recipe.name})" in body, f"{recipe.name} is not in {where}"


@pytest.mark.parametrize("recipe", RECIPES, ids=[recipe.name for recipe in RECIPES])
def test_every_image_renders_in_its_section_of_the_help_browser(qapp, recipe):
    """Drawn, not just referenced: an image inside a list item, or one whose
    file the browser cannot find, would otherwise be a blank line."""
    from PyQt5.QtCore import QUrl
    from PyQt5.QtGui import QImage, QPixmap, QTextDocument

    from daubed.ui.help_browser import _SOURCE_PROPERTY, HelpBrowserDialog

    dialog = HelpBrowserDialog(None)
    try:
        if recipe.section:
            assert dialog.select_section(recipe.page, recipe.section)
        else:
            dialog.select_slug(recipe.page)
        document = dialog._browser.document()
        sources, block = [], document.begin()
        while block.isValid():
            fragments = block.begin()
            while not fragments.atEnd():
                char = fragments.fragment().charFormat()
                if char.isImageFormat():
                    image = char.toImageFormat()
                    sources.append(image.stringProperty(_SOURCE_PROPERTY) or image.name())
                fragments += 1
            block = block.next()
        source = f"images/{recipe.name}"
        section_images = {
            f"images/{other.name}"
            for other in RECIPES
            if (other.page, other.section) == (recipe.page, recipe.section)
        }
        assert sorted(sources) == sorted(section_images)
        resource = document.resource(QTextDocument.ImageResource, QUrl(source))
        assert isinstance(resource, (QImage, QPixmap)) and resource.width() > 0
    finally:
        dialog.deleteLater()


def test_every_image_reference_has_alt_text():
    for slug, alt, path in _references():
        assert alt.strip(), f"{slug}: {path} has no alt text"


def test_every_image_is_followed_by_an_italic_caption():
    for page in load_pages():
        lines = page.body.splitlines()
        for index, line in enumerate(lines):
            if not _IMAGE_LINE.match(line):
                continue
            following = [text for text in lines[index + 1 :] if text.strip()]
            assert following and _CAPTION.match(following[0]), (
                f"{page.slug}: {line.strip()} has no caption under it"
            )


def test_every_image_is_within_its_size_budget():
    for path in IMAGES_DIR.iterdir():
        assert path.stat().st_size <= MAX_IMAGE_BYTES, f"{path.name} is over budget"


def test_the_images_directory_is_within_its_size_budget():
    total = sum(path.stat().st_size for path in IMAGES_DIR.iterdir())
    assert total <= MAX_DIRECTORY_BYTES


# ----------------------------------------------------------------------
# Effect galleries
# ----------------------------------------------------------------------

#: A paragraph or bullet opening with a bold title: an entry, not a mention.
_ENTRY_OPENING = re.compile(r"^(?:- )?\*\*([^*]+)\*\*")


def _section_body(page_slug: str, section_slug: str) -> str:
    (page,) = [page for page in load_pages() if page.slug == page_slug]
    _intro, sections = sections_of(page)
    (body,) = [section.body for section in sections if section.slug == section_slug]
    return body


def _entry_titles(body: str) -> list[str]:
    """The titles entries open with in `body`, in order."""
    titles, previous = [], ""
    for line in body.splitlines():
        match = _ENTRY_OPENING.match(line)
        if match and (line.startswith("- ") or not previous.strip()):
            titles.append(match.group(1))
        previous = line
    return titles


@pytest.mark.parametrize("gallery", GALLERIES, ids=[gallery.name for gallery in GALLERIES])
def test_every_gallery_shows_what_its_operations_do_now(gallery):
    """A gallery is recomputed and compared with the shipped picture, so a
    changed operation or showcase value cannot leave it drifting."""
    from PIL import Image

    with Image.open(IMAGES_DIR / gallery.name) as image:
        shipped = np.asarray(image.convert("RGB")).astype(int)
    cells = gallery.all_cells()
    assert shipped.shape[1::-1] == gallery_size(len(cells), gallery.columns)
    stale = []
    for cell, (x, y) in zip(cells, gallery_cells(len(cells), gallery.columns)):
        expected = gallery_cell(cell.op, cell.values, gallery.card).astype(int)
        region = shipped[y : y + CELL_SIZE, x : x + CELL_SIZE]
        if np.abs(region - expected).max() > 1:
            stale.append(cell_label(cell.op))
    assert not stale, (
        f"{gallery.name} no longer matches {', '.join(stale)}: run "
        f".venv/bin/python tools/help_screenshots.py --only {gallery.name}"
    )


def test_every_operation_is_in_one_gallery_or_named_as_not_in_one():
    pictured = [cell.op for gallery in GALLERIES for cell in gallery.cells]
    assert len(pictured) == len(set(pictured)), "an operation is in two galleries"
    groups = (set(pictured), set(GALLERY_EXCLUDED))
    for index, group in enumerate(groups):
        for other in groups[index + 1 :]:
            assert not group & other, f"listed twice: {sorted(group & other)}"
    menu_ops = {
        name for name, cls in OPERATIONS.items() if cls.menu in (MENU_ADJUSTMENTS, MENU_EFFECTS)
    }
    listed = set().union(*groups)
    assert menu_ops - listed == set(), "give each a gallery cell or a GALLERY_EXCLUDED reason"
    assert listed - menu_ops == set(), "not an Adjustments or Effects operation"
    for reason in GALLERY_EXCLUDED.values():
        assert reason.strip()


@pytest.mark.parametrize("gallery", GALLERIES, ids=[gallery.name for gallery in GALLERIES])
def test_a_gallery_pictures_the_entries_of_its_section_in_their_order(gallery):
    assert len(gallery.all_cells()) <= MAX_CELLS
    assert 1 <= gallery.columns <= MAX_COLUMNS
    entries = _entry_titles(_section_body(gallery.page, gallery.section))
    labels = [cell_label(cell.op) for cell in gallery.cells]
    missing = [label for label in labels if label not in entries]
    assert not missing, f"no entry opens in {gallery.section} for {missing}"
    assert labels == sorted(labels, key=entries.index), "cells out of the section's order"
    # The other direction: every operation with an entry here is pictured or
    # excused. Extremes Gradient opens entries on two pages and is pictured once.
    pictured = {cell.op for other in GALLERIES for cell in other.cells}
    unpictured = [
        name
        for name, cls in OPERATIONS.items()
        if cls.menu in (MENU_ADJUSTMENTS, MENU_EFFECTS)
        and cell_label(name) in entries
        and name not in pictured
        and name not in GALLERY_EXCLUDED
    ]
    assert not unpictured, f"{gallery.section} has entries for {unpictured} but no cells"


@pytest.mark.parametrize("gallery", GALLERIES, ids=[gallery.name for gallery in GALLERIES])
def test_showcase_values_name_options_the_operation_has(gallery):
    """A renamed option would otherwise fall back to its default unnoticed."""
    for cell in gallery.cells:
        declared = {option.name for option in OPERATIONS[cell.op]().options_schema()}
        unknown = set(cell.values) - declared
        assert not unknown, f"{cell.op} has no option {sorted(unknown)}"
        if "seed" in declared:
            assert "seed" in cell.values, f"{cell.op}: name the seed the picture uses"
