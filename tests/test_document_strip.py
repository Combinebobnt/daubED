"""The document strip: rendering, the thumbnail cache, and the
click-to-switch and close-x hit-testing.

Rendering coverage: the thumbnail cache, its fingerprint key, the mandatory
`.copy()` on a cached thumbnail, and the dirty marker's active/inactive
asymmetry. Hit-testing coverage: `_cell_rects`-driven hit-testing routes a click
to `documentActivated` or `documentCloseRequested`, never both, and the
close-x wins when the two overlap.
"""

from __future__ import annotations

import numpy as np
import pytest
from PyQt5.QtCore import QPointF, QRect, Qt
from PyQt5.QtGui import QColor, QImage, QMouseEvent, QPalette

from daubed.core.document import Document
from daubed.core.document_groups import DocumentGroups
from daubed.core.document_set import DocumentSet, OpenDocument
from daubed.core.geometry import Size
from daubed.core.history import commands
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.render.compositor import DocumentCompositor
from daubed.ui import themes
from daubed.ui.document_strip import (
    AUTO_SCROLL_STEP,
    CELL_MARGIN,
    DEFAULT_THUMBNAIL_BOX,
    DIRTY_DOT_SIZE,
    DOCUMENT_STRIP_OBJECT_NAME,
    MAX_THUMBNAIL_BOX,
    MIN_THUMBNAIL_BOX,
    NO_DOCUMENTS_TEXT,
    DocumentStrip,
    active_marker_colour,
    contrast_ratio,
    legal_slot,
)


def _document(size: tuple[int, int] = (8, 6), fill: int = 1) -> Document:
    entries = np.zeros((4, 4), dtype=np.uint8)
    entries[:, 3] = 255
    entries[0, 3] = 0
    entries[1] = [200, 40, 40, 255]
    width, height = size
    pixels = np.full((height, width), fill, dtype=np.uint8)
    return Document(
        size=Size(width, height),
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=pixels, name="Background")],
        palette=Palette(entries=entries, trns_length=1),
    )


@pytest.fixture
def strip(qapp):
    widget = DocumentStrip()
    yield widget
    widget.deleteLater()


def rendered(widget) -> QImage:
    image = QImage(widget.size(), QImage.Format_ARGB32)
    image.fill(0)
    widget.render(image)
    return image


def test_the_strip_has_an_object_name(strip):
    """`saveState` skips a toolbar without one, warning to stderr where
    nobody reads it, so the layout would silently fail to persist."""
    assert strip.objectName() == DOCUMENT_STRIP_OBJECT_NAME


def test_the_strip_is_confined_to_the_top_and_bottom_areas(strip):
    """A horizontal thumbnail row dragged into a side dock area is a broken
    layout with no graceful degradation, unlike a row of buttons."""
    assert strip.allowedAreas() == (Qt.TopToolBarArea | Qt.BottomToolBarArea)


def test_with_no_documents_the_strip_still_paints_something(strip):
    """A band Qt reports and nothing paints reads to the density harness as
    geometry that is a fiction, and it says so."""
    strip.resize(300, 60)
    strip.refresh(DocumentSet(), None, False)
    image = rendered(strip._content)
    # Uniform image would mean nothing was drawn; the placeholder text must
    # put at least one non-background pixel on screen.
    colours = {
        image.pixel(x, y)
        for x in range(image.width())
        for y in range(image.height())
    }
    assert len(colours) > 1
    assert NO_DOCUMENTS_TEXT  # sanity: the constant is not empty


# ----------------------------------------------------------------------
# Thumbnail cache: the fingerprint key and the mandatory .copy()
# ----------------------------------------------------------------------


def test_a_thumbnail_is_not_recomputed_when_the_fingerprint_is_unchanged(strip):
    """The cache's whole reason to exist: calling `refresh` twice with no
    document edit between them must not re-run `composite()` and rescale."""
    document = _document()
    compositor = DocumentCompositor(document)
    docset = DocumentSet()
    docset.insert(OpenDocument(document=document))

    strip.refresh(docset, compositor, False)
    first = strip._content._cache[docset.active.uid]
    strip.refresh(docset, compositor, False)
    second = strip._content._cache[docset.active.uid]
    # Same fingerprint and, since nothing recomputed, the exact same QImage
    # object rather than a new one carrying identical pixels.
    assert first[0] == second[0]
    assert first[1] is second[1]


def test_a_stroke_invalidates_the_cached_thumbnail(strip):
    """The cache key is the compositor fingerprint, never `Document.revision`:
    a paint tool bumps only `Layer.revision`, so this is the case a
    revision-keyed cache would miss entirely."""
    document = _document()
    compositor = DocumentCompositor(document)
    docset = DocumentSet()
    docset.insert(OpenDocument(document=document))

    strip.refresh(docset, compositor, False)
    before = strip._content._cache[docset.active.uid]

    layer = document.layers[0]
    layer.pixels[:, :] = 2
    layer.touch()
    compositor.invalidate(accounts_for=layer)

    strip.refresh(docset, compositor, False)
    after = strip._content._cache[docset.active.uid]
    assert before[0] != after[0]
    assert before[1] is not after[1]


def _bytes(image: QImage) -> bytes:
    return image.constBits().asstring(image.byteCount())


def test_a_deferred_refresh_renders_nothing_until_its_timer_then_a_fresh_thumbnail(
    strip, qapp
):
    """**Named control.** A deferred refresh must not composite: that is the
    whole saving on a held Undo. Once the timer fires, the cached thumbnail
    must equal the one a fresh strip renders synchronously. Red if the
    timer's callback never renders (the cache stays at the old picture)."""
    document = _document()
    compositor = DocumentCompositor(document)
    docset = DocumentSet()
    docset.insert(OpenDocument(document=document))
    strip.refresh(docset, compositor, False)
    before = strip._content._cache[docset.active.uid]

    layer = document.layers[0]
    layer.pixels[:, :] = 2
    layer.touch()
    compositor.invalidate(accounts_for=layer)
    strip.refresh(docset, compositor, False, deferred=True)
    assert strip._content._cache[docset.active.uid] is before
    assert compositor.dirty_rect is not None

    strip.render_pending()
    after = strip._content._cache[docset.active.uid]
    fresh = DocumentStrip()
    fresh.refresh(docset, DocumentCompositor(document), False)
    expected = fresh._content._cache[docset.active.uid]
    fresh.deleteLater()
    assert after[0] == expected[0]
    assert _bytes(after[1]) == _bytes(expected[1])
    assert _bytes(after[1]) != _bytes(before[1])


def test_a_pending_render_is_flushed_when_the_compositor_changes(strip):
    """Opening a group makes each member active through a deferred refresh;
    the one being left must still be rendered, against its own compositor,
    before the next one's refresh replaces it."""
    first, second = _document(fill=1), _document(fill=2)
    docset = DocumentSet()
    docset.insert(OpenDocument(document=first))
    strip.refresh(docset, DocumentCompositor(first), False, deferred=True)
    first_uid = docset.active.uid
    assert first_uid not in strip._content._cache

    docset.insert(OpenDocument(document=second))
    assert docset.active.uid != first_uid
    strip.refresh(docset, DocumentCompositor(second), False, deferred=True)

    assert first_uid in strip._content._cache
    assert docset.active.uid not in strip._content._cache


def test_a_synchronous_refresh_cancels_a_pending_render(strip):
    document = _document()
    compositor = DocumentCompositor(document)
    docset = DocumentSet()
    docset.insert(OpenDocument(document=document))
    strip.refresh(docset, compositor, False, deferred=True)
    strip.refresh(docset, compositor, False)
    assert docset.active.uid in strip._content._cache
    assert not strip._content._render_timer.isActive()


def test_the_cached_thumbnail_is_a_copy_not_a_view_onto_the_compositor(strip):
    """**Named control.** A document sized exactly to the thumbnail box makes
    `QImage.scaled` take its implicit-shared shortcut (identical target and
    source size), so a document at exactly 48x48 is the one case that
    reproduces the aliasing this test exists to catch.

    Revert the `.copy()` in `_StripCanvas._render_thumbnail` (return `reduced`
    directly) and this fails: the second `composite()` call, which reuses the
    compositor's own buffer, writes straight through the uncopied thumbnail
    too.
    """
    document = _document(
        size=(strip._content.thumbnail_box, strip._content.thumbnail_box)
    )
    compositor = DocumentCompositor(document)
    docset = DocumentSet()
    docset.insert(OpenDocument(document=document))

    strip.refresh(docset, compositor, False)
    cached = strip._content._cache[docset.active.uid][1]
    before = cached.copy()

    layer = document.layers[0]
    layer.pixels[:, :] = 2
    layer.touch()
    compositor.invalidate(accounts_for=layer)
    compositor.composite()  # recomposite into the same live buffer

    assert cached.constBits().asstring(cached.byteCount()) == before.constBits().asstring(
        before.byteCount()
    )


# ----------------------------------------------------------------------
# Dirty marker
# ----------------------------------------------------------------------


def test_a_clean_document_carries_no_dirty_dot(strip):
    document = _document()
    docset = DocumentSet()
    docset.insert(OpenDocument(document=document))
    compositor = DocumentCompositor(document)

    strip.resize(300, 60)
    strip.refresh(docset, compositor, False)
    assert strip._content._is_dirty(docset.active) is False


def test_an_unclean_document_carries_a_dirty_dot(strip):
    """The same source the window title's own `*` marker reads, so the two
    never disagree about whether a document has unsaved changes."""
    document = _document()
    docset = DocumentSet()
    docset.insert(OpenDocument(document=document))
    compositor = DocumentCompositor(document)
    # A recorded edit, via `core/history/commands.py` like every other edit
    # in the program, so `history.is_clean` actually moves.
    commands.add_layer(document, Layer(pixels=np.zeros((6, 8), np.uint8), name="L2"))

    strip.resize(300, 60)
    strip.refresh(docset, compositor, False)
    assert strip._content._is_dirty(docset.active) is True


def _dot_centre(box):
    """The dirty dot's centre: top-left corner, inset by 2."""
    return (box.left() + 2 + DIRTY_DOT_SIZE // 2, box.top() + 2 + DIRTY_DOT_SIZE // 2)


def _close_fill_point(box):
    """Inside the close badge's fill, clear of the x's strokes: half way across
    and a sixth of the way down the top-right 12px box, inset by 2."""
    from daubed.ui.document_strip import CLOSE_BUTTON_SIZE

    left = box.right() - 1 - CLOSE_BUTTON_SIZE
    return (left + CLOSE_BUTTON_SIZE // 2, box.top() + 2 + CLOSE_BUTTON_SIZE // 6)


def test_the_modified_marker_is_the_icon_badge(strip):
    """The dirty marker is the icon set's amber badge, not a plain dot, in
    the top-left corner. Its centre sits inside the fill, clear of the rim
    and of antialiasing, so the pixel there is the badge colour exactly."""
    from daubed.ui.icon_art import BADGE_AMBER as AMBER
    from daubed.ui.icon_art import RED

    document = _document()
    docset = DocumentSet()
    docset.insert(OpenDocument(document=document))
    commands.add_layer(document, Layer(pixels=np.zeros((6, 8), np.uint8), name="L2"))
    strip.resize(300, 60)
    strip.refresh(docset, DocumentCompositor(document), False)

    box = next(iter(strip._content._cell_rects())).box
    image = rendered(strip._content)
    assert image.pixelColor(*_dot_centre(box)).rgb() == AMBER.rgb()
    # Both badges on one dirty cell, each in its own corner.
    assert image.pixelColor(*_close_fill_point(box)).rgb() == RED.rgb()


def test_the_close_marker_is_the_icon_badge_filling_the_same_hit_box(strip):
    """The close x is the icon set's red badge, drawn over exactly its 12px
    top-right hit box, inset by 2 from the top and right edges."""
    from daubed.ui.document_strip import CLOSE_BUTTON_SIZE
    from daubed.ui.icon_art import RED

    document = _document()
    docset = DocumentSet()
    docset.insert(OpenDocument(document=document))
    strip.resize(300, 60)
    strip.refresh(docset, DocumentCompositor(document), False)

    cell = next(iter(strip._content._cell_rects()))
    close = cell.close_rect
    assert (close.right(), close.top()) == (cell.box.right() - 2, cell.box.top() + 2)
    assert (close.width(), close.height()) == (CLOSE_BUTTON_SIZE, CLOSE_BUTTON_SIZE)
    point = (close.left() + CLOSE_BUTTON_SIZE // 2, close.top() + CLOSE_BUTTON_SIZE // 6)
    assert point == _close_fill_point(cell.box)
    assert rendered(strip._content).pixelColor(*point).rgb() == RED.rgb()


def test_the_top_left_corner_activates_rather_than_closes(strip):
    """Where the close x used to sit is plain thumbnail now: a click there
    activates, and only the top-right corner closes."""
    docset, first, second = _two_entries()
    strip.resize(300, 60)
    strip.refresh(docset, DocumentCompositor(second.document), False)

    activated = []
    closed = []
    strip.documentActivated.connect(activated.append)
    strip.documentCloseRequested.connect(closed.append)

    from PyQt5.QtCore import QPoint

    box = next(iter(strip._content._cell_rects())).box
    _click(strip._content, QPoint(box.left() + 8, box.top() + 8))
    assert (activated, closed) == ([0], [])
    _click(strip._content, QPoint(box.right() - 8, box.top() + 8))
    assert (activated, closed) == ([0], [0])


def test_both_badges_look_the_same_under_every_theme(strip, qapp):
    """They sit over a thumbnail, not the theme, so they are drawn in fixed
    colours: a theme's black ink made the x and the dirty ring read dark."""
    from daubed.ui.document_strip import (
        CLOSE_BUTTON_SIZE,
        CLOSE_ICON_NAME,
        MODIFIED_ICON_NAME,
    )
    from daubed.ui.theme import apply_theme

    def pixels(name, side):
        image = strip._content._badge(name, side).toImage()
        return bytes(image.bits().asstring(image.byteCount()))

    badges = ((CLOSE_ICON_NAME, CLOSE_BUTTON_SIZE), (MODIFIED_ICON_NAME, DIRTY_DOT_SIZE))
    apply_theme(qapp, "light")
    light = [pixels(*badge) for badge in badges]
    apply_theme(qapp, "dark")
    dark = [pixels(*badge) for badge in badges]
    for badge, before, after in zip(badges, light, dark):
        assert before == after, badge[0]


def test_the_active_entrys_border_uses_the_highlight_colour(strip):
    """`_paint_cell` used to draw every entry's border identically; the
    active entry must now read `QPalette.Highlight` (lifted to 3:1 where the
    theme falls short) where every other cell still reads the ordinary
    `mid()` grey."""
    documents = [_document(), _document()]
    docset = DocumentSet()
    for doc in documents:
        docset.insert(OpenDocument(document=doc))
    docset.activate(1)
    assert docset.active is docset[1]

    strip.resize(300, 60)
    strip.refresh(docset, DocumentCompositor(documents[1]), False)

    image = rendered(strip._content)
    highlight = active_marker_colour(strip._content.palette())
    mid = strip._content.palette().mid().color()
    for cell in strip._content._cell_rects():
        # The original border stays in place; extra weight grows outward.
        got = image.pixelColor(cell.box.center().x(), cell.box.top())
        want = highlight if cell.index == 1 else mid
        assert (got.red(), got.green(), got.blue()) == (
            want.red(), want.green(), want.blue()
        ), f"cell {cell.index} border colour is {got.getRgb()}, expected {want.getRgb()}"
        # `box.bottom() - 1`: one pixel inward of where the border path
        # itself already paints (`box.bottom()`, the box's own last row, the
        # same ring every ordinary `mid()` border already occupies).
        # Measured directly (`QPainter.drawRect`, offscreen platform): a
        # width-2 pen bleeds outward on the top/left edges (harmless, into
        # the inter-cell margin) but adds exactly this extra *inward* row on
        # the bottom/right edges, one ring deeper into the thumbnail than
        # any width-1 border ever reaches.
        inward = image.pixelColor(cell.box.center().x(), cell.box.bottom() - 1)
        assert (inward.red(), inward.green(), inward.blue()) != (
            highlight.red(), highlight.green(), highlight.blue()
        ), f"cell {cell.index} border bled a pixel inward over the thumbnail"


@pytest.mark.parametrize("theme", themes.NAMES[1:])
def test_the_active_marker_clears_3_to_1_against_the_strip_background(strip, qapp, theme):
    """Measured on rendered pixels, marker against the background beside it.
    Dark's own `Highlight` is 2.27:1 there; Light's 3.21:1 stays untouched."""
    from daubed.ui.theme import apply_theme

    apply_theme(qapp, theme)
    document = _document()
    docset = DocumentSet()
    docset.insert(OpenDocument(document=document))
    strip.resize(300, 60)
    strip.refresh(docset, DocumentCompositor(document), False)

    image = rendered(strip._content)
    cell = next(iter(strip._content._cell_rects()))
    marker = image.pixelColor(cell.box.center().x(), cell.box.top())
    background = image.pixelColor(cell.box.center().x(), 0)
    assert marker.rgb() == active_marker_colour(strip._content.palette()).rgb()
    assert contrast_ratio(marker, background) >= 3.0, (
        f"{theme}: marker {marker.name()} on {background.name()} is "
        f"{contrast_ratio(marker, background):.2f}:1"
    )
    if theme == "light":
        assert marker.rgb() == strip._content.palette().color(QPalette.Highlight).rgb()


@pytest.mark.parametrize("theme", ["light", "dark"])
@pytest.mark.parametrize("size", [MIN_THUMBNAIL_BOX, DEFAULT_THUMBNAIL_BOX, MAX_THUMBNAIL_BOX])
def test_the_active_cell_has_a_three_pixel_outer_frame(strip, qapp, theme, size):
    """Named control: restoring the old one-pixel marker loses both outer rings."""
    from daubed.ui.theme import apply_theme

    apply_theme(qapp, theme)
    docset, first, second = _two_entries()
    strip.set_thumbnail_box(size)
    strip.refresh(docset, DocumentCompositor(second.document), False)
    canvas = strip._content
    image = rendered(canvas)
    inactive, active = list(canvas._cell_rects())
    marker = active_marker_colour(canvas.palette()).rgb()
    box = active.box
    for offset in range(3):
        for x, y in (
            (box.center().x(), box.top() - offset),
            (box.center().x(), box.bottom() + offset),
            (box.left() - offset, box.center().y()),
            (box.right() + offset, box.center().y()),
        ):
            assert image.pixelColor(x, y).rgb() == marker, (theme, size, offset, x, y)
    assert image.pixelColor(inactive.box.center().x(), inactive.box.top() - 1).rgb() != marker
    assert image.pixelColor(box.center().x(), box.top() - 3).rgb() != marker


@pytest.mark.parametrize("theme", ["light", "dark"])
@pytest.mark.parametrize("size", [MIN_THUMBNAIL_BOX, DEFAULT_THUMBNAIL_BOX, MAX_THUMBNAIL_BOX])
def test_only_multi_selected_cells_have_a_two_pixel_inset_ring(strip, qapp, theme, size):
    from daubed.ui.theme import apply_theme

    apply_theme(qapp, theme)
    docset, entries = _n_entries(3)
    strip.set_thumbnail_box(size)
    strip.refresh(docset, None)
    canvas = strip._content
    baseline = rendered(canvas)
    selected = {entries[0].uid, entries[-1].uid}
    strip.refresh(docset, None, selected_uids=selected)
    selected.clear()
    image = rendered(canvas)
    marker = active_marker_colour(canvas.palette()).rgb()
    cells = list(canvas._cell_rects())
    for cell in cells:
        for inset in (1, 2):
            for x, y in (
                (cell.box.center().x(), cell.box.top() + inset),
                (cell.box.center().x(), cell.box.bottom() - inset),
                (cell.box.left() + inset, cell.box.center().y()),
                (cell.box.right() - inset, cell.box.center().y()),
            ):
                assert (image.pixelColor(x, y).rgb() == marker) is (cell.index != 1), (
                    theme, size, cell.index, inset, x, y,
                )
        # Compare every pixel, not just the ring's midpoint: all new ink must
        # stay inside that cell and exactly two pixels inside its border.
        for y in range(cell.box.top(), cell.box.bottom() + 1):
            for x in range(cell.box.left(), cell.box.right() + 1):
                depth = min(
                    x - cell.box.left(), cell.box.right() - x,
                    y - cell.box.top(), cell.box.bottom() - y,
                )
                if depth not in (1, 2) or cell.index == 1:
                    assert image.pixel(x, y) == baseline.pixel(x, y), (theme, size, x, y)
    # A theme switch must not be needed to reach the selection colour.
    background = image.pixelColor(cells[0].box.center().x(), 0)
    ink = image.pixelColor(cells[0].box.center().x(), cells[0].box.top() + 1)
    assert contrast_ratio(ink, background) >= 3.0


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_a_lone_active_cell_has_no_selection_ring(strip, qapp, theme):
    """Named control: painting for len(selected_uids) == 1 adds inward ink."""
    from daubed.ui.theme import apply_theme

    apply_theme(qapp, theme)
    docset = DocumentSet()
    docset.insert(OpenDocument(document=_document()))
    strip.refresh(docset, None)
    canvas = strip._content
    baseline = rendered(canvas)
    strip.refresh(docset, None, selected_uids=[docset.active.uid])
    image = rendered(canvas)
    assert _bytes(image) == _bytes(baseline)
    box = next(iter(canvas._cell_rects())).box
    marker = active_marker_colour(canvas.palette()).rgb()
    for inset in (1, 2):
        assert image.pixelColor(box.center().x(), box.top() + inset).rgb() != marker


@pytest.mark.parametrize("theme", ["light", "dark"])
@pytest.mark.parametrize("size", [MIN_THUMBNAIL_BOX, DEFAULT_THUMBNAIL_BOX, MAX_THUMBNAIL_BOX])
def test_selection_rings_leave_neighbour_gaps_and_group_dividers_unchanged(
    strip, qapp, tmp_path, theme, size,
):
    from daubed.ui.theme import apply_theme

    apply_theme(qapp, theme)
    docset = DocumentSet()
    entries = [_entry_with_path(tmp_path / f"{index}.png") for index in range(4)]
    for entry in entries:
        docset.insert(entry)
    groups = DocumentGroups()
    groups.add("Pair", paths=[entries[1].path, entries[2].path])
    strip.set_thumbnail_box(size)
    strip.refresh(docset, None, groups=groups)
    canvas = strip._content
    cells = list(canvas._cell_rects())
    baseline = rendered(canvas)
    strip.refresh(docset, None, groups=groups, selected_uids=[entry.uid for entry in entries])
    image = rendered(canvas)
    boxes = [cell.box for cell in cells]
    for y in range(image.height()):
        for x in range(image.width()):
            if not any(box.contains(x, y) for box in boxes):
                assert image.pixel(x, y) == baseline.pixel(x, y), (theme, size, x, y)
    y = cells[1].box.center().y()
    before = cells[1].box.left() - CELL_MARGIN // 2 - 1
    after = cells[2].box.right() + CELL_MARGIN // 2 + 1
    divider = canvas.palette().mid().color().rgb()
    assert image.pixelColor(before, y).rgb() == divider
    assert image.pixelColor(after, y).rgb() == divider
    for left, right in zip(cells, cells[1:]):
        assert right.box.left() - left.box.right() - 1 == 4
        # Ring stops one pixel before either cell's edge, never in the gap.
        for x in range(left.box.right() + 1, right.box.left()):
            assert image.pixel(x, y) == baseline.pixel(x, y)


def test_a_default_refresh_clears_the_previous_selection_ring(strip):
    docset, first, second = _two_entries()
    strip.refresh(docset, None)
    baseline = rendered(strip._content)
    strip.refresh(docset, None, selected_uids=[first.uid, second.uid])
    assert _bytes(rendered(strip._content)) != _bytes(baseline)
    strip.refresh(docset, None)
    assert _bytes(rendered(strip._content)) == _bytes(baseline)


def test_selection_ring_does_not_paint_on_a_collapsed_chip(strip, tmp_path):
    docset, first, second = _two_entries()
    first.path = tmp_path / "hidden.png"
    groups = DocumentGroups()
    groups.add("Hidden", paths=[first.path])
    groups.set_collapsed("Hidden", True)
    strip.refresh(docset, None, groups=groups)
    canvas = strip._content
    baseline = rendered(canvas)
    strip.refresh(docset, None, groups=groups, selected_uids=[first.uid, second.uid])
    image = rendered(canvas)
    chip = next(iter(canvas._cell_rects()))
    assert chip.kind == "chip"
    for y in range(chip.box.top(), chip.box.bottom() + 1):
        for x in range(chip.box.left(), chip.box.right() + 1):
            assert image.pixel(x, y) == baseline.pixel(x, y)


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_only_the_active_cells_letterbox_has_a_selection_tint(strip, qapp, theme):
    """Named control: restoring the old unfilled marker leaves identical backdrops."""
    from daubed.ui.theme import apply_theme

    apply_theme(qapp, theme)
    docset, first, second = _two_entries()
    for index, entry in enumerate(docset):
        docset.activate(index)
        strip.refresh(docset, DocumentCompositor(entry.document), False)
    canvas = strip._content
    image = rendered(canvas)
    first_cell, second_cell = list(canvas._cell_rects())
    # The 8:6 image leaves six clear rows at the top of its 48px cell.
    before = image.pixelColor(first_cell.box.center().x(), first_cell.box.top() + 2)
    selected = image.pixelColor(second_cell.box.center().x(), second_cell.box.top() + 2)
    marker = active_marker_colour(canvas.palette())
    assert selected.rgb() != before.rgb()
    assert selected.rgb() != marker.rgb()
    for base, tinted, ink in zip(before.getRgb()[:3], selected.getRgb()[:3], marker.getRgb()[:3]):
        assert min(base, ink) <= tinted <= max(base, ink)

    docset.activate(0)
    strip.refresh(docset, DocumentCompositor(first.document), False)
    switched = rendered(canvas)
    assert (
        switched.pixelColor(first_cell.box.center().x(), first_cell.box.top() + 2).rgb()
        == selected.rgb()
    )
    assert (
        switched.pixelColor(second_cell.box.center().x(), second_cell.box.top() + 2).rgb()
        == before.rgb()
    )


@pytest.mark.parametrize("theme", ["light", "dark"])
@pytest.mark.parametrize("size", [MIN_THUMBNAIL_BOX, MAX_THUMBNAIL_BOX])
@pytest.mark.parametrize("dimensions", [(32, 32), (8, 6), (6, 8)])
@pytest.mark.parametrize("fill", [0, 1], ids=["transparent", "opaque"])
def test_the_active_marker_preserves_every_thumbnail_pixel_inside_the_border(
    strip, qapp, theme, size, dimensions, fill
):
    from daubed.ui.theme import apply_theme

    apply_theme(qapp, theme)
    document = _document(size=dimensions, fill=fill)
    docset = DocumentSet()
    docset.insert(OpenDocument(document=document))
    docset.insert(OpenDocument(document=_document()))
    strip.set_thumbnail_box(size)
    docset.activate(0)
    strip.refresh(docset, DocumentCompositor(document), False)
    canvas = strip._content
    active = rendered(canvas)
    cell = next(iter(canvas._cell_rects()))
    thumbnail = canvas._cache[docset.active.uid][1]
    target = QRect(
        cell.box.x() + (size - thumbnail.width()) // 2,
        cell.box.y() + (size - thumbnail.height()) // 2,
        thumbnail.width(),
        thumbnail.height(),
    ).intersected(cell.box.adjusted(1, 1, -1, -1))
    docset.activate(1)
    strip.refresh(docset, DocumentCompositor(docset.active.document), False)
    inactive = rendered(canvas)
    for y in range(target.top(), target.bottom() + 1):
        for x in range(target.left(), target.right() + 1):
            if cell.close_rect.contains(x, y):
                continue
            assert active.pixel(x, y) == inactive.pixel(x, y), (theme, size, x, y)


def _opaque_solid_document(rgb: tuple[int, int, int]) -> Document:
    """A fully opaque, single flat colour, truecolour document.

    Deliberately not `_document()` above: that helper's palette leaves most
    indices fully transparent, so a rendered cell shows the widget's own
    background wherever the image doesn't, which trivially satisfies "more
    than one colour" whether or not a paint bug ever fired. This helper's
    colour is the only thing that can legitimately appear at a pixel deep
    inside the thumbnail, away from the border, dirty dot and close-x.
    """
    pixels = np.empty((6, 8, 4), dtype=np.uint8)
    pixels[:, :, 0] = rgb[0]
    pixels[:, :, 1] = rgb[1]
    pixels[:, :, 2] = rgb[2]
    pixels[:, :, 3] = 255
    return Document(
        size=Size(8, 6), kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels, name="L0")]
    )


def test_dirtying_an_earlier_entry_does_not_paint_over_later_cells(strip):
    """**Real bug, found by the user, 2026-08-30**: editing an early document
    left every later cell in the strip solid white. `_paint_dirty_marker`
    sets the brush to paint the dot and never resets it, so `_paint_cell`'s
    own `drawRect` border call for every *subsequent* cell in the same
    `paintEvent` loop fills its whole box with that leftover brush, painting
    directly over the image `drawImage` just drew. Only the ones painted
    after the first dirty cell are affected, which is exactly the reported
    shape: the last-opened document was never affected (nothing paints after
    it), a middle one only broke the ones after it, and the first one broke
    every other one.
    """
    colours = [(200, 40, 40), (40, 160, 40), (40, 40, 200)]
    documents = [_opaque_solid_document(c) for c in colours]
    docset = DocumentSet()
    for doc in documents:
        docset.insert(OpenDocument(document=doc))
    strip.resize(300, 60)

    # Populate every entry's own cached thumbnail, the way switching through
    # each of them for real would (`activate_document` renders the
    # outgoing thumbnail before switching away).
    for i, doc in enumerate(documents):
        docset.activate(i)
        strip.refresh(docset, DocumentCompositor(doc), False)

    # Only the first document becomes dirty; the other two stay clean.
    extra_pixels = np.zeros((6, 8, 4), dtype=np.uint8)
    commands.add_layer(documents[0], Layer(pixels=extra_pixels, name="L2"))
    docset.activate(0)
    strip.refresh(docset, DocumentCompositor(documents[0]), False)

    image = rendered(strip._content)
    for cell in strip._content._cell_rects():
        index, entry, box = cell.index, cell.entry, cell.box
        # The box centre, well inside the thumbnail's own area and nowhere
        # near the border, the dirty dot (top-left corner) or the close-x
        # (top-right corner): the one pixel a correct render and the brush-leak
        # bug must disagree about.
        centre = box.center()
        got = image.pixelColor(centre)
        want = colours[index]
        assert (got.red(), got.green(), got.blue()) == want, (
            f"cell {index} (uid={entry.uid}) centre pixel is "
            f"{(got.red(), got.green(), got.blue())}, expected {want} - "
            "painted over by a leftover brush from an earlier cell's dirty dot"
        )


def test_a_live_tool_dirties_only_the_active_entry(strip):
    """`_may_discard`-shaped logic reads `is_clean` or a live tool, but only
    the active document can have anything live: the marker reflects that
    asymmetry rather than treating every entry as if it could be. Two entries,
    both otherwise clean, the second active: a live tool must mark only the
    second, even though `active_tool_live` is a single flag with no per-entry
    shape of its own.
    """
    first_document = _document()
    second_document = _document()
    docset = DocumentSet()
    first = OpenDocument(document=first_document)
    second = OpenDocument(document=second_document)
    docset.insert(first)
    docset.insert(second)
    assert docset.active is second

    strip.resize(300, 60)
    strip.refresh(docset, DocumentCompositor(second_document), True)
    assert strip._content._is_dirty(first) is False
    assert strip._content._is_dirty(second) is True


# ----------------------------------------------------------------------
# Configurable thumbnail size
# ----------------------------------------------------------------------


def test_a_mid_stroke_size_change_keeps_the_dirty_dot(strip):
    """`set_thumbnail_box` rescales the cache but must leave `_active_tool_live`
    (and everything else `refresh` stores) alone: a live tool's dirty dot is
    unrelated to thumbnail size, and the two are set by entirely separate
    calls, so nothing about resizing should be able to lose it."""
    document = _document()
    docset = DocumentSet()
    docset.insert(OpenDocument(document=document))
    compositor = DocumentCompositor(document)

    strip.resize(300, 60)
    strip.refresh(docset, compositor, True)  # a live tool, no committed edit
    assert strip._content._is_dirty(docset.active) is True

    strip.set_thumbnail_box(MAX_THUMBNAIL_BOX)

    assert strip._content._is_dirty(docset.active) is True


def test_cycling_the_thumbnail_size_keeps_every_open_sprites_thumbnail_correct(strip):
    """The eyes-on ask ("open six sprites; set the size to 32, 64 and 128 in
    turn; confirm every thumbnail redraws immediately, no blank cells,
    nothing painting outside the strip"), reduced to the two claims a pixel
    grab can actually check. Existing coverage only ever used two documents
    and a single size change; this is six, cycled through all three named
    sizes, so a regression that only shows up past the second entry or the
    second resize has somewhere to hide."""
    colours = [
        (200, 40, 40),
        (40, 200, 40),
        (40, 40, 200),
        (200, 200, 40),
        (200, 40, 200),
        (40, 200, 200),
    ]
    documents = [_opaque_solid_document(c) for c in colours]
    docset = DocumentSet()
    for doc in documents:
        docset.insert(OpenDocument(document=doc))
    strip.resize(900, MAX_THUMBNAIL_BOX + 2 * CELL_MARGIN + 20)

    # Populate every entry's own cached thumbnail once, the way visiting each
    # of the six sprites for real would. Deliberately *not* refreshed again
    # per size below: the non-active five have to survive on the resize's own
    # rescale, exactly the path a revisit would paper over.
    for i, doc in enumerate(documents):
        docset.activate(i)
        strip.refresh(docset, DocumentCompositor(doc), False)

    for size in (MIN_THUMBNAIL_BOX, 64, MAX_THUMBNAIL_BOX):
        strip.set_thumbnail_box(size)

        image = rendered(strip._content)
        for cell in strip._content._cell_rects():
            index, entry, box = cell.index, cell.entry, cell.box
            assert strip._content.rect().contains(box), (
                f"at box={size}, cell {index}'s box {box} paints outside the "
                "strip's own widget area"
            )
            got = image.pixelColor(box.center())
            want = colours[index]
            assert (got.red(), got.green(), got.blue()) == want, (
                f"at box={size}, cell {index} (uid={entry.uid}) centre is "
                f"{(got.red(), got.green(), got.blue())}, expected {want} - "
                "a blank or leftover-cached cell"
            )


def test_shrinking_the_box_does_not_paint_a_cached_image_over_its_neighbour(strip):
    """**Named control 1, and the one that decides the cache design.** Both
    entries are cached at 128px, the box then shrinks to the default, and the
    non-active entry (index 0) must still read its own colour, with no ink
    left of `CELL_MARGIN`.

    Red by omitting the rescale in `set_thumbnail_box` (return early instead
    of looping over `self._cache`): the non-active entry's cached image stays
    128px, `_paint_cell` centres it in the now-48px cell by subtraction, and a
    128px image in a 48px box gives a negative `target` offset that paints
    over the previous cell and the toolbar edge.
    """
    colours = [(200, 40, 40), (40, 160, 40)]
    documents = [_opaque_solid_document(c) for c in colours]
    docset = DocumentSet()
    for doc in documents:
        docset.insert(OpenDocument(document=doc))

    strip.set_thumbnail_box(MAX_THUMBNAIL_BOX)
    strip.resize(500, MAX_THUMBNAIL_BOX + 2 * CELL_MARGIN + 20)
    # Populate every entry's own cache at the large box, the same way
    # `test_dirtying_an_earlier_entry_does_not_paint_over_later_cells` does.
    for i, doc in enumerate(documents):
        docset.activate(i)
        strip.refresh(docset, DocumentCompositor(doc), False)

    # Doc 1 (index 1) stays active across the shrink; doc 0 is the
    # non-active entry the rescale has to reach.
    strip.set_thumbnail_box(DEFAULT_THUMBNAIL_BOX)

    image = rendered(strip._content)
    cell_box = next(iter(strip._content._cell_rects())).box
    got = image.pixelColor(cell_box.center())
    assert (got.red(), got.green(), got.blue()) == colours[0], (
        "cell 0's own centre pixel does not read its own document's colour "
        "after shrinking the box - the stale 128px thumbnail is still "
        "painted there"
    )

    left_margin_width = CELL_MARGIN
    for x in range(left_margin_width):
        for y in range(image.height()):
            colour = image.pixelColor(x, y)
            rgb = (colour.red(), colour.green(), colour.blue())
            assert rgb not in colours, (
                f"ink at ({x}, {y}) left of CELL_MARGIN reads {rgb} - a "
                "stale oversized thumbnail painted past its own cell"
            )


def _checkerboard_document(size: int) -> Document:
    """Fine detail, opaque and truecolour, so a two-stage
    downsample-then-upsample loses information a direct single-stage render
    at the target size keeps. A flat-colour document cannot distinguish the
    two: every pixel of every intermediate would read the same either way.
    """
    xs, ys = np.meshgrid(np.arange(size), np.arange(size))
    checker = (((xs // 2) + (ys // 2)) % 2).astype(np.uint8) * 255
    pixels = np.empty((size, size, 4), dtype=np.uint8)
    pixels[:, :, 0] = checker
    pixels[:, :, 1] = checker
    pixels[:, :, 2] = checker
    pixels[:, :, 3] = 255
    return Document(
        size=Size(size, size),
        kind=PixelKind.RGBA8,
        layers=[Layer(pixels=pixels, name="L0")],
    )


def test_a_size_change_re_renders_the_active_entry_sharp(strip):
    """**Named control 2.** After a size change with no document edit, the
    active entry's cached `QImage` must match a fresh direct render from the
    compositor at the new size, not merely be *some* new, correctly-sized
    object: an object-identity-and-size check alone cannot fail here, since
    `set_thumbnail_box`'s own rescale step already replaces every cached
    entry (including the active one) with a new, correctly-sized `QImage`
    regardless of whether `_sync_cache` ever runs. Only pixel content tells
    a fresh render apart from a blurry upscale of the old, smaller one, which
    is why the source document needs real detail: a flat colour cannot
    distinguish the two paths.

    Red by leaving the box out of the cache key (`cached[0] == fingerprint`
    instead of `cached[0] == (fingerprint, self._box)`): the fingerprint has
    not moved, so `_sync_cache` returns early, and the active entry is left
    holding the rescale step's blurry upscale rather than a fresh render.

    Driven through `DocumentStrip.set_thumbnail_box`, never by calling
    `strip.refresh(...)` by hand: a test that refreshes itself supplies the
    trigger the setter is supposed to carry, which would go green even while
    the running program stayed blurry.
    """
    document = _checkerboard_document(64)
    compositor = DocumentCompositor(document)
    docset = DocumentSet()
    docset.insert(OpenDocument(document=document))

    strip.refresh(docset, compositor, False)
    before = strip._content._cache[docset.active.uid]

    strip.set_thumbnail_box(MAX_THUMBNAIL_BOX)
    after = strip._content._cache[docset.active.uid]

    assert after[1] is not before[1]
    assert after[1].width() == MAX_THUMBNAIL_BOX
    assert after[1].height() == MAX_THUMBNAIL_BOX

    fresh = compositor.composite().scaled(
        MAX_THUMBNAIL_BOX,
        MAX_THUMBNAIL_BOX,
        Qt.KeepAspectRatio,
        Qt.SmoothTransformation,
    )
    assert after[1].constBits().asstring(after[1].byteCount()) == fresh.constBits().asstring(
        fresh.byteCount()
    ), (
        "the active entry after a size change is not a fresh direct render "
        "from the compositor - it reads as a blurry upscale of the old, "
        "smaller cached thumbnail instead"
    )


def test_a_non_active_entry_stays_visible_after_a_size_change(strip):
    """**Named control 3, the one that distinguishes the two designs.** After
    a size change, every cell's centre pixel is its own document's colour,
    not the widget background.

    Red by `self._cache.clear()` in place of the rescale: `_sync_cache`
    recomputes the active entry only, so a cleared non-active entry paints as
    a bare border until the user visits it. If this cannot be made to fail,
    the rescale is unjustified and the simpler clear should be used instead.
    """
    colours = [(200, 40, 40), (40, 160, 40), (40, 40, 200)]
    documents = [_opaque_solid_document(c) for c in colours]
    docset = DocumentSet()
    for doc in documents:
        docset.insert(OpenDocument(document=doc))

    strip.resize(500, MAX_THUMBNAIL_BOX + 2 * CELL_MARGIN + 20)
    for i, doc in enumerate(documents):
        docset.activate(i)
        strip.refresh(docset, DocumentCompositor(doc), False)

    strip.set_thumbnail_box(MAX_THUMBNAIL_BOX)

    image = rendered(strip._content)
    for cell in strip._content._cell_rects():
        index, entry, box = cell.index, cell.entry, cell.box
        got = image.pixelColor(box.center())
        want = colours[index]
        assert (got.red(), got.green(), got.blue()) == want, (
            f"cell {index} (uid={entry.uid}) centre pixel is "
            f"{(got.red(), got.green(), got.blue())}, expected {want} - "
            "a non-active entry went blank after a size change"
        )


# ----------------------------------------------------------------------
# Cache eviction
# ----------------------------------------------------------------------


def test_discard_drops_a_cached_thumbnail_by_uid(strip):
    document = _document()
    compositor = DocumentCompositor(document)
    docset = DocumentSet()
    entry = OpenDocument(document=document)
    docset.insert(entry)

    strip.refresh(docset, compositor, False)
    assert entry.uid in strip._content._cache

    strip.discard(entry.uid)

    assert entry.uid not in strip._content._cache


def test_discard_on_an_uncached_uid_is_a_no_op(strip):
    """Called for a document opened but never activated, which has never had
    a thumbnail rendered - must not raise."""
    strip.discard(999)


# ----------------------------------------------------------------------
# Click-to-switch and the close-x
# ----------------------------------------------------------------------


def _two_entries():
    docset = DocumentSet()
    first = OpenDocument(document=_document())
    second = OpenDocument(document=_document())
    docset.insert(first)
    docset.insert(second)
    return docset, first, second


def _click(widget, pos) -> None:
    from PyQt5.QtCore import QEvent

    event = QMouseEvent(
        QEvent.MouseButtonPress, QPointF(pos), Qt.LeftButton, Qt.LeftButton, Qt.NoModifier
    )
    widget.mousePressEvent(event)


def _send(widget, kind, pos, button=Qt.LeftButton, modifiers=Qt.NoModifier) -> None:
    """Drive one handler directly, the house pattern for mouse input under the
    offscreen platform. Separate from `_click` so a test can press, move and
    release as three observable steps rather than one gesture."""
    from PyQt5.QtCore import QEvent

    held = Qt.NoButton if kind == QEvent.MouseButtonRelease else button
    event = QMouseEvent(kind, QPointF(pos), button, held, modifiers)
    {
        QEvent.MouseButtonPress: widget.mousePressEvent,
        QEvent.MouseMove: widget.mouseMoveEvent,
        QEvent.MouseButtonRelease: widget.mouseReleaseEvent,
    }[kind](event)


def test_a_click_inside_a_thumbnail_emits_documentActivated(strip):
    docset, first, second = _two_entries()
    strip.resize(300, 60)
    strip.refresh(docset, DocumentCompositor(second.document), False)

    activated = []
    closed = []
    strip.documentActivated.connect(activated.append)
    strip.documentCloseRequested.connect(closed.append)

    box = next(iter(strip._content._cell_rects())).box
    _click(strip._content, box.center())

    assert activated == [0]
    assert closed == []


def test_a_click_on_the_close_x_emits_documentCloseRequested_not_activated(strip):
    """The close-x must win when it overlaps the cell's own box: a click
    there must close, never activate-then-do-nothing."""
    docset, first, second = _two_entries()
    strip.resize(300, 60)
    strip.refresh(docset, DocumentCompositor(second.document), False)

    activated = []
    closed = []
    strip.documentActivated.connect(activated.append)
    strip.documentCloseRequested.connect(closed.append)

    close_rect = next(iter(strip._content._cell_rects())).close_rect
    _click(strip._content, close_rect.center())

    assert closed == [0]
    assert activated == []


def test_a_click_on_the_second_cell_names_index_one(strip):
    docset, first, second = _two_entries()
    strip.resize(300, 60)
    strip.refresh(docset, DocumentCompositor(second.document), False)

    activated = []
    strip.documentActivated.connect(activated.append)

    cells = list(strip._content._cell_rects())
    box = cells[1].box
    _click(strip._content, box.center())

    assert activated == [1]


def test_a_click_outside_every_cell_emits_neither_signal(strip):
    docset, first, second = _two_entries()
    strip.resize(300, 60)
    strip.refresh(docset, DocumentCompositor(second.document), False)

    activated = []
    closed = []
    strip.documentActivated.connect(activated.append)
    strip.documentCloseRequested.connect(closed.append)

    from PyQt5.QtCore import QPoint

    # Clears the row by 3px, the way the original literal (55) did at the
    # default 48px box (4 + 48 + 3). Derived from the canvas's own box rather
    # than left literal: at any box >= 52 a literal y=55 would land inside a
    # cell instead and silently invert this test.
    below_row = CELL_MARGIN + strip._content.thumbnail_box + 3
    _click(strip._content, QPoint(290, below_row))

    assert activated == []
    assert closed == []


@pytest.mark.parametrize("index", [0, 1])
def test_a_plain_document_click_emits_documentClicked_only_on_release(strip, index):
    from PyQt5.QtCore import QEvent

    docset, first, second = _two_entries()
    strip.refresh(docset, None)
    canvas = strip._content
    point = list(canvas._cell_rects())[index].box.center()
    signals = []
    strip.documentActivated.connect(lambda i: signals.append(("active", i)))
    strip.documentClicked.connect(lambda i: signals.append(("click", i)))
    _send(canvas, QEvent.MouseButtonPress, point)
    assert signals == [("active", index)]
    _send(canvas, QEvent.MouseButtonRelease, point)
    assert signals == [("active", index), ("click", index)]


@pytest.mark.parametrize("index", [0, 1], ids=["selected-member", "active"])
def test_a_plain_click_collapses_selection_even_on_the_active_thumbnail(strip, index):
    """Named control: forwarding release as activation leaves both selected."""
    from PyQt5.QtCore import QEvent

    docset, first, second = _two_entries()
    docset.toggle_selected(first.uid)
    strip.refresh(docset, None)
    strip.documentActivated.connect(docset.activate)
    strip.documentClicked.connect(lambda i: docset.select_only(docset[i].uid))
    canvas = strip._content
    point = list(canvas._cell_rects())[index].box.center()
    _send(canvas, QEvent.MouseButtonPress, point)
    assert docset.selection() == [first, second]
    _send(canvas, QEvent.MouseButtonRelease, point)
    assert docset.selection() == [docset[index]]


def test_a_plain_release_on_a_different_or_closed_document_is_not_a_click(strip):
    from PyQt5.QtCore import QEvent

    docset, first, second = _two_entries()
    strip.refresh(docset, None)
    canvas = strip._content
    cells = list(canvas._cell_rects())
    clicked = []
    strip.documentClicked.connect(clicked.append)
    _send(canvas, QEvent.MouseButtonPress, cells[0].box.center())
    _send(canvas, QEvent.MouseButtonRelease, cells[1].box.center())
    assert clicked == []
    _send(canvas, QEvent.MouseButtonPress, cells[0].box.center())
    docset.remove_at(0)
    strip.refresh(docset, None)
    _send(canvas, QEvent.MouseButtonRelease, cells[0].box.center())
    assert clicked == []


def test_a_plain_release_resolves_the_clicked_uid_after_an_index_shift(strip):
    from PyQt5.QtCore import QEvent

    docset, entries = _n_entries(3)
    strip.refresh(docset, None)
    canvas = strip._content
    point = list(canvas._cell_rects())[1].box.center()
    clicked = []
    strip.documentClicked.connect(clicked.append)
    _send(canvas, QEvent.MouseButtonPress, point)
    docset.reorder([entries[0].uid], None)
    strip.refresh(docset, None)
    point = list(canvas._cell_rects())[0].box.center()
    _send(canvas, QEvent.MouseButtonRelease, point)
    assert clicked == [0]


@pytest.mark.parametrize(
    "modifiers, mode, indices",
    [
        (Qt.ControlModifier, "toggle", [1]),
        (Qt.ShiftModifier, "range", [1, 2, 3]),
        (Qt.ControlModifier | Qt.ShiftModifier, "range-add", [1, 2, 3]),
    ],
)
@pytest.mark.parametrize("reverse", [False, True])
def test_modifier_presses_request_visible_uids_without_activation_or_drag(
    strip, modifiers, mode, indices, reverse,
):
    from PyQt5.QtCore import QEvent, QPoint

    docset, entries = _n_entries(4)
    docset.activate(1 if reverse else 3)
    strip.refresh(docset, None)
    canvas = strip._content
    cells = list(canvas._cell_rects())
    target = 3 if reverse else 1
    expected = [target] if mode == "toggle" else indices
    requested, activated, clicked, reordered = [], [], [], []
    strip.documentSelectRequested.connect(lambda uids, how: requested.append((uids, how)))
    strip.documentActivated.connect(activated.append)
    strip.documentClicked.connect(clicked.append)
    strip.reorderRequested.connect(lambda uids, before: reordered.append((uids, before)))
    point = cells[target].box.center()
    _send(canvas, QEvent.MouseButtonPress, point, modifiers=modifiers)
    assert requested == [([entries[index].uid for index in expected], mode)]
    assert canvas._press_cell is None
    assert canvas._press_pos is None
    far = QPoint(cells[0].box.left(), point.y())
    _send(canvas, QEvent.MouseMove, far, modifiers=modifiers)
    assert not canvas._dragging
    _send(canvas, QEvent.MouseButtonRelease, far, modifiers=modifiers)
    assert (activated, clicked, reordered) == ([], [], [])
    assert docset.active is entries[1 if reverse else 3]


@pytest.mark.parametrize("modifiers", [Qt.ShiftModifier, Qt.ControlModifier | Qt.ShiftModifier])
def test_a_modifier_range_skips_collapsed_members_and_closed_chips(strip, tmp_path, modifiers):
    from PyQt5.QtCore import QEvent

    docset = DocumentSet()
    entries = [_entry_with_path(tmp_path / f"{index}.png") for index in range(5)]
    for entry in entries:
        docset.insert(entry)
    groups = DocumentGroups()
    groups.add("Hidden", paths=[entries[1].path, entries[2].path])
    groups.set_collapsed("Hidden", True)
    groups.add("Closed", paths=[tmp_path / "closed.png"])
    docset.activate(0)
    strip.refresh(docset, None, groups=groups)
    canvas = strip._content
    cells = list(canvas._cell_rects())
    assert [cell.kind for cell in cells] == ["document", "chip", "document", "document", "chip"]
    requested = []
    strip.documentSelectRequested.connect(lambda uids, mode: requested.append((uids, mode)))
    point = cells[3].box.center()
    _send(canvas, QEvent.MouseButtonPress, point, modifiers=modifiers)
    _send(canvas, QEvent.MouseButtonRelease, point, modifiers=modifiers)
    mode = "range-add" if modifiers & Qt.ControlModifier else "range"
    assert requested == [([entries[index].uid for index in (0, 3, 4)], mode)]


@pytest.mark.parametrize("closed", [False, True])
@pytest.mark.parametrize(
    "modifiers", [Qt.ControlModifier, Qt.ShiftModifier, Qt.ControlModifier | Qt.ShiftModifier],
)
def test_chips_ignore_selection_modifiers_and_toggle_on_release(strip, tmp_path, closed, modifiers):
    from PyQt5.QtCore import QEvent

    docset, entries = _n_entries(2)
    path = tmp_path / "group.png"
    groups = DocumentGroups()
    groups.add("Group", paths=[path])
    groups.set_collapsed("Group", True)
    if not closed:
        docset.insert(_entry_with_path(path))
    strip.refresh(docset, None, groups=groups)
    canvas = strip._content
    chip = list(canvas._cell_rects())[-1]
    requested, clicked, toggled = [], [], []
    strip.documentSelectRequested.connect(lambda uids, mode: requested.append((uids, mode)))
    strip.documentClicked.connect(clicked.append)
    strip.groupToggleRequested.connect(toggled.append)
    _send(canvas, QEvent.MouseButtonPress, chip.box.center(), modifiers=modifiers)
    assert requested == clicked == toggled == []
    _send(canvas, QEvent.MouseButtonRelease, chip.box.center(), modifiers=modifiers)
    assert (requested, clicked, toggled) == ([], [], ["Group"])


@pytest.mark.parametrize("modifiers", [Qt.NoModifier, Qt.ControlModifier, Qt.ShiftModifier])
def test_a_close_x_never_requests_selection_or_a_plain_click(strip, modifiers):
    from PyQt5.QtCore import QEvent

    docset, first, second = _two_entries()
    strip.refresh(docset, None)
    canvas = strip._content
    point = next(iter(canvas._cell_rects())).close_rect.center()
    requested, clicked, closed = [], [], []
    strip.documentSelectRequested.connect(lambda uids, mode: requested.append((uids, mode)))
    strip.documentClicked.connect(clicked.append)
    strip.documentCloseRequested.connect(closed.append)
    _send(canvas, QEvent.MouseButtonPress, point, modifiers=modifiers)
    _send(canvas, QEvent.MouseButtonRelease, point, modifiers=modifiers)
    assert (requested, clicked, closed) == ([], [], [0])


def test_dragging_a_selected_thumbnail_keeps_selection_and_moves_only_that_uid(strip):
    """Named control: moving documentClicked to press collapses the selection."""
    docset, entries = _n_entries(4)
    a, b, c, active = entries
    docset.toggle_selected(b.uid)
    docset.toggle_selected(a.uid)
    strip.refresh(docset, None)
    strip.documentActivated.connect(docset.activate)
    strip.documentClicked.connect(lambda index: docset.select_only(docset[index].uid))
    clicked = []
    strip.documentClicked.connect(clicked.append)
    reordered = _wire_reorder(strip, docset)
    canvas = strip._content
    _drag(canvas, _centre_x(canvas, 1), canvas._movable_cells()[-1].box.right())
    assert reordered == [([b.uid], None)]
    assert list(docset) == [a, c, active, b]
    assert docset.selection() == [a, active, b]
    assert clicked == []


# ----------------------------------------------------------------------
# Document groups: collapse, chips, tooltips
# ----------------------------------------------------------------------


def _entry_with_path(path, fill: int = 1) -> OpenDocument:
    return OpenDocument(document=_document(fill=fill), path=path)


def test_a_collapsed_groups_open_members_become_one_chip_cell(strip, tmp_path):
    a = tmp_path / "a.png"
    b = tmp_path / "b.png"
    docset = DocumentSet()
    docset.insert(_entry_with_path(a))
    docset.insert(_entry_with_path(b))
    groups = DocumentGroups()
    groups.add("Imps", paths=[a, b])
    groups.set_collapsed("Imps", True)

    strip.resize(400, 60)
    strip.refresh(docset, None, False, groups=groups)

    cells = list(strip._content._cell_rects())
    assert len(cells) == 1
    assert cells[0].kind == "chip"
    assert cells[0].group_name == "Imps"
    assert cells[0].entry is None


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_a_collapsed_chip_marks_only_its_active_member(strip, qapp, tmp_path, theme):
    """Named control: omitting the chip's marker loses the frame and tint.

    Both open members can select the chip; closed groups can never select it.
    The marker must leave the count, tooltip and corner badges intact.
    """
    from daubed.ui.document_strip import CHIP_LABEL_BAND_HEIGHT
    from daubed.ui.icon_art import BADGE_AMBER, RED
    from daubed.ui.theme import apply_theme

    apply_theme(qapp, theme)
    paths = [tmp_path / f"{name}.png" for name in "abcde"]
    docset = DocumentSet()
    for path in paths[:3]:
        docset.insert(_entry_with_path(path))
    docset.insert(OpenDocument(document=_document()))
    groups = DocumentGroups()
    groups.add("Imps", paths=[*paths[:2], paths[3]])
    groups.add("Zombies", paths=[paths[2]])
    groups.add("Closed", paths=[paths[4]])
    for name in ("Imps", "Zombies", "Closed"):
        groups.set_collapsed(name, True)
    commands.add_layer(
        docset[0].document, Layer(pixels=np.zeros((6, 8), np.uint8), name="L2")
    )

    canvas = strip._content
    caption_reference = None
    for index in (1, 2, 3, 0):
        docset.activate(index)
        strip.refresh(docset, None, False, groups=groups)
        image = rendered(canvas)
        marker = active_marker_colour(canvas.palette()).rgb()
        for cell in canvas._cell_rects():
            if cell.kind != "chip":
                continue
            selected = docset.active.uid in cell.uids
            for offset in range(3):
                got = image.pixelColor(cell.box.center().x(), cell.box.top() - offset)
                assert (got.rgb() == marker) is selected, (theme, index, cell.group_name)
            if cell.group_name == "Imps":
                assert canvas._tooltip_for(cell) == "Imps (3 images)"
                assert image.pixelColor(*_dot_centre(cell.box)).rgb() == BADGE_AMBER.rgb()
                assert image.pixelColor(*_close_fill_point(cell.box)).rgb() == RED.rgb()
                centre = image.pixelColor(cell.box.center())
                background = image.pixelColor(cell.box.center().x(), 0)
                assert (centre.rgb() != background.rgb()) is selected
                caption_pixels = {
                    (x, y)
                    for x in range(cell.box.left() + 2, cell.box.right() - 1)
                    for y in range(cell.box.bottom() - CHIP_LABEL_BAND_HEIGHT, cell.box.bottom())
                    if image.pixelColor(x, y).rgb() == QColor(Qt.white).rgb()
                }
                assert caption_pixels
                if caption_reference is None:
                    caption_reference = caption_pixels
                assert caption_pixels == caption_reference


def test_an_open_group_is_bracketed_by_dividers_on_both_sides(strip, tmp_path):
    """The eyes-on ask this pins: a contiguous open (uncollapsed) group's
    document cells get a divider line before the first and after the last,
    so the strip visibly brackets the run, per `_paint_dividers`'s own
    stated contract. Verified red-then-green against dropping the
    `_paint_dividers` call inside `paintEvent`."""
    a = tmp_path / "a.png"
    b = tmp_path / "b.png"
    outsider = tmp_path / "outsider.png"
    docset = DocumentSet()
    docset.insert(_entry_with_path(a))
    docset.insert(_entry_with_path(b))
    docset.insert(_entry_with_path(outsider))
    groups = DocumentGroups()
    groups.add("Imps", paths=[a, b])  # left uncollapsed: an open, bracketed run

    strip.resize(400, 60)
    strip.refresh(docset, None, False, groups=groups)

    cells = list(strip._content._cell_rects())
    kinds = [(cell.kind, cell.group_name) for cell in cells]
    assert kinds == [("document", "Imps"), ("document", "Imps"), ("document", None)]
    first_box, last_box = cells[0].box, cells[1].box

    expected = strip._content.palette().mid().color()
    expected_rgb = (expected.red(), expected.green(), expected.blue())
    image = rendered(strip._content)
    y = CELL_MARGIN + strip._content.thumbnail_box // 2

    before_x = first_box.left() - (CELL_MARGIN // 2) - 1
    after_x = last_box.right() + (CELL_MARGIN // 2) + 1
    before = image.pixelColor(before_x, y)
    after = image.pixelColor(after_x, y)
    assert (before.red(), before.green(), before.blue()) == expected_rgb
    assert (after.red(), after.green(), after.blue()) == expected_rgb

    # Negative control: no divider between the two grouped cells themselves,
    # or past the ungrouped third cell.
    middle_x = (first_box.right() + last_box.left()) // 2
    middle = image.pixelColor(middle_x, y)
    assert (middle.red(), middle.green(), middle.blue()) != expected_rgb


def test_an_ungrouped_document_still_shows_a_plain_cell_beside_a_collapsed_group(
    strip, tmp_path
):
    a = tmp_path / "a.png"
    b = tmp_path / "b.png"
    outsider = tmp_path / "outsider.png"
    docset = DocumentSet()
    docset.insert(_entry_with_path(a))
    docset.insert(_entry_with_path(b))
    docset.insert(_entry_with_path(outsider))
    groups = DocumentGroups()
    groups.add("Imps", paths=[a, b])
    groups.set_collapsed("Imps", True)

    strip.resize(400, 60)
    strip.refresh(docset, None, False, groups=groups)

    cells = list(strip._content._cell_rects())
    kinds = [(cell.kind, cell.group_name) for cell in cells]
    assert kinds == [("chip", "Imps"), ("document", None)]


def test_a_fully_closed_group_shows_a_chip_appended_at_the_end(strip, tmp_path):
    a = tmp_path / "a.png"
    missing_member = tmp_path / "not_open.png"
    docset = DocumentSet()
    docset.insert(_entry_with_path(a))
    groups = DocumentGroups()
    groups.add("Imps", paths=[a])  # open: not a closed-group chip
    groups.add("Zombies", paths=[missing_member])  # fully closed

    strip.resize(400, 60)
    strip.refresh(docset, None, False, groups=groups)

    cells = list(strip._content._cell_rects())
    kinds = [(cell.kind, cell.group_name) for cell in cells]
    assert kinds == [("document", "Imps"), ("chip", "Zombies")]


def test_a_group_with_no_members_at_all_shows_no_chip(strip):
    docset = DocumentSet()
    groups = DocumentGroups()
    groups.add("Empty")

    strip.resize(400, 60)
    strip.refresh(docset, None, False, groups=groups)

    assert list(strip._content._cell_rects()) == []


def test_refresh_without_groups_keeps_the_ungrouped_shape(strip):
    """`groups` is a trailing keyword: every call site and test written
    before the strip drew groups still works with no changes."""
    docset, first, second = _two_entries()
    strip.refresh(docset, DocumentCompositor(second.document), False)
    cells = list(strip._content._cell_rects())
    assert len(cells) == 2
    assert all(cell.kind == "document" for cell in cells)


def test_sizehint_counts_cells_not_documents(strip, tmp_path):
    """**Named requirement**: `sizeHint` counts cells, not documents. A
    three-member collapsed group is one cell, not three."""
    paths = [tmp_path / f"m{n}.png" for n in range(3)]
    docset = DocumentSet()
    for path in paths:
        docset.insert(_entry_with_path(path))
    groups = DocumentGroups()
    groups.add("Imps", paths=paths)
    groups.set_collapsed("Imps", True)

    strip.refresh(docset, None, False, groups=groups)
    box = strip._content.thumbnail_box
    expected = CELL_MARGIN + 1 * (box + CELL_MARGIN)
    assert strip._content.sizeHint().width() == expected


def test_a_chip_click_toggles_and_never_activates_a_document(strip, tmp_path):
    """**Positive control.** A chip's `index` field is not a `DocumentSet`
    index: a click on a chip must fire `groupToggleRequested` and must
    never fire `documentActivated`.

    Verified red-then-green: emitting `cell.index` unconditionally in
    `mousePressEvent` (skipping the `cell.kind` dispatch) makes this raise
    `IndexError` out of the mouse handler instead of passing, because a
    chip's placeholder index (-1) fails `DocumentSet.activate`'s bounds
    check the moment `MainWindow.activate_document` is wired to the signal;
    even measured at this widget's own boundary, without a window in the
    loop, the leaked value is observably the chip's placeholder index
    (`activated == [-1]`) rather than nothing, which is the defect either
    way.
    """
    a = tmp_path / "a.png"
    docset = DocumentSet()
    docset.insert(_entry_with_path(a))
    groups = DocumentGroups()
    groups.add("Imps", paths=[a])
    groups.set_collapsed("Imps", True)

    strip.resize(400, 60)
    strip.refresh(docset, None, False, groups=groups)

    activated = []
    toggled = []
    strip.documentActivated.connect(activated.append)
    strip.groupToggleRequested.connect(toggled.append)

    from PyQt5.QtCore import QEvent

    cell = next(iter(strip._content._cell_rects()))
    _send(strip._content, QEvent.MouseButtonPress, cell.box.center())
    # Two phases, not one: "exactly one toggle after press and release" is
    # equally true of a toggle that still fires on press, so the empty list
    # here is the half that pins where it moved to.
    assert toggled == []
    _send(strip._content, QEvent.MouseButtonRelease, cell.box.center())

    assert toggled == ["Imps"]
    assert activated == []


def test_a_chip_close_x_click_emits_groupCloseRequested_not_toggle(strip, tmp_path):
    a = tmp_path / "a.png"
    docset = DocumentSet()
    docset.insert(_entry_with_path(a))
    groups = DocumentGroups()
    groups.add("Imps", paths=[a])
    groups.set_collapsed("Imps", True)

    strip.resize(400, 60)
    strip.refresh(docset, None, False, groups=groups)

    toggled = []
    closed = []
    strip.groupToggleRequested.connect(toggled.append)
    strip.groupCloseRequested.connect(closed.append)

    cell = next(iter(strip._content._cell_rects()))
    _click(strip._content, cell.close_rect.center())

    assert closed == ["Imps"]
    assert toggled == []


def test_a_chips_close_x_sits_top_right_like_a_documents(strip, tmp_path):
    """Chips share the document cell's corner, so the close x is in the same
    place on every cell in the row."""
    from PyQt5.QtCore import QPoint

    from daubed.ui.icon_art import RED

    a = tmp_path / "a.png"
    docset = DocumentSet()
    docset.insert(_entry_with_path(a))
    groups = DocumentGroups()
    groups.add("Imps", paths=[a])
    groups.set_collapsed("Imps", True)
    strip.resize(400, 60)
    strip.refresh(docset, None, False, groups=groups)

    cell = next(iter(strip._content._cell_rects()))
    assert cell.kind == "chip"
    close = cell.close_rect
    assert (close.right(), close.top()) == (cell.box.right() - 2, cell.box.top() + 2)
    image = rendered(strip._content)
    assert image.pixelColor(*_close_fill_point(cell.box)).rgb() == RED.rgb()

    toggled = []
    closed = []
    strip.groupToggleRequested.connect(toggled.append)
    strip.groupCloseRequested.connect(closed.append)
    from PyQt5.QtCore import QEvent

    old_corner = QPoint(cell.box.left() + 8, cell.box.top() + 8)
    _send(strip._content, QEvent.MouseButtonPress, old_corner)
    _send(strip._content, QEvent.MouseButtonRelease, old_corner)
    assert (toggled, closed) == (["Imps"], [])


def test_reverting_the_kind_dispatch_leaks_the_chip_placeholder_index(
    strip, tmp_path, monkeypatch
):
    """The control above, made to fail on purpose, to prove it discriminates.

    Patches `mousePressEvent` to the obvious pre-dispatch shape
    (unconditionally emitting `cell.index`), confirming a chip click
    then leaks its placeholder index onto `documentActivated` rather than
    firing `groupToggleRequested`.
    """
    from daubed.ui import document_strip as strip_module

    a = tmp_path / "a.png"
    docset = DocumentSet()
    docset.insert(_entry_with_path(a))
    groups = DocumentGroups()
    groups.add("Imps", paths=[a])
    groups.set_collapsed("Imps", True)
    strip.resize(400, 60)
    strip.refresh(docset, None, False, groups=groups)

    def broken_mouse_press(self, event):
        from PyQt5.QtCore import Qt as _Qt

        if event.button() != _Qt.LeftButton:
            return
        pos = event.pos()
        for cell in self._cell_rects():
            if cell.box.contains(pos):
                self.documentActivated.emit(cell.index)
                return

    monkeypatch.setattr(
        strip_module._StripCanvas, "mousePressEvent", broken_mouse_press
    )

    activated = []
    strip.documentActivated.connect(activated.append)
    cell = next(iter(strip._content._cell_rects()))
    _click(strip._content, cell.box.center())

    assert activated == [-1], (
        "the broken dispatch was expected to leak the chip's placeholder "
        "index onto documentActivated"
    )


def test_a_collapsed_groups_dirty_member_paints_the_dirty_dot_on_its_chip(
    strip, tmp_path
):
    """**Positive control, redesigned.** The obvious control is a per-cell
    centre-pixel assertion, the shape
    `test_dirtying_an_earlier_entry_does_not_paint_over_later_cells` already
    uses, and that does not work here: `_paint_dirty_marker` draws at the
    box's *top-left corner* (`box.left() + 2, box.top() + 2`), and a chip
    carries no thumbnail, so the box centre never touches the dot and there
    is no document colour there either to read instead. The cited
    precedent's centre-pixel check catches a brush-leak filling a whole
    cell, a different failure from "is the dot drawn at all".

    Sampling the dot rect's own centre instead: a dirty member's chip must
    show the modified badge's amber fill there, and a chip for an all-clean
    group must show the plain background instead, which is the negative
    control confirming the positive one is not simply "always true".

    Verified red-then-green by clearing `_paint_dirty_marker`'s call inside
    `_paint_chip`.
    """
    a = tmp_path / "a.png"
    b = tmp_path / "b.png"
    dirty_doc = _document(fill=1)
    commands.add_layer(
        dirty_doc, Layer(pixels=np.zeros((6, 8), np.uint8), name="L2")
    )

    dot_point = _dot_centre

    from daubed.ui.icon_art import BADGE_AMBER as AMBER

    expected_rgb = (AMBER.red(), AMBER.green(), AMBER.blue())

    dirty_docset = DocumentSet()
    dirty_docset.insert(OpenDocument(document=dirty_doc, path=a))
    dirty_docset.insert(_entry_with_path(b))
    groups = DocumentGroups()
    groups.add("Imps", paths=[a, b])
    groups.set_collapsed("Imps", True)

    strip.resize(400, 60)
    strip.refresh(dirty_docset, None, False, groups=groups)
    dirty_cell = next(iter(strip._content._cell_rects()))
    dirty_image = rendered(strip._content)
    dirty_rgb = dirty_image.pixelColor(*dot_point(dirty_cell.box))
    assert (dirty_rgb.red(), dirty_rgb.green(), dirty_rgb.blue()) == expected_rgb

    # Negative control: a fully clean group's chip paints no dot at the same
    # spot, confirming the positive assertion is not simply always true.
    clean_docset = DocumentSet()
    clean_docset.insert(_entry_with_path(a))
    clean_docset.insert(_entry_with_path(b))
    strip.refresh(clean_docset, None, False, groups=groups)
    clean_cell = next(iter(strip._content._cell_rects()))
    clean_image = rendered(strip._content)
    clean_rgb = clean_image.pixelColor(*dot_point(clean_cell.box))
    assert (clean_rgb.red(), clean_rgb.green(), clean_rgb.blue()) != expected_rgb


def test_tooltip_text_for_a_document_cell_is_its_full_path(strip, tmp_path):
    a = tmp_path / "a.png"
    docset = DocumentSet()
    docset.insert(_entry_with_path(a))
    strip.refresh(docset, None, False)
    cell = next(iter(strip._content._cell_rects()))
    assert strip._content._tooltip_for(cell) == str(a)


def test_tooltip_text_for_a_chip_names_the_group_and_its_count(strip, tmp_path):
    a = tmp_path / "a.png"
    b = tmp_path / "b.png"
    docset = DocumentSet()
    docset.insert(_entry_with_path(a))
    docset.insert(_entry_with_path(b))
    groups = DocumentGroups()
    groups.add("Imps", paths=[a, b])
    groups.set_collapsed("Imps", True)
    strip.refresh(docset, None, False, groups=groups)
    cell = next(iter(strip._content._cell_rects()))
    text = strip._content._tooltip_for(cell)
    assert "Imps" in text
    assert "2" in text


def test_a_chip_counts_two_open_copies_of_one_member_as_two(strip, tmp_path):
    """A group records each member once, so a group holding two open copies of
    one file used to read "1 image" while hiding both of them."""
    a = tmp_path / "a.png"
    a.write_bytes(b"")
    docset = DocumentSet()
    docset.insert(_entry_with_path(a))
    docset.insert(_entry_with_path(a))
    groups = DocumentGroups()
    groups.add("Imps", paths=[a])
    groups.set_collapsed("Imps", True)
    strip.refresh(docset, None, False, groups=groups)
    cell = next(iter(strip._content._cell_rects()))
    assert "2 images" in strip._content._tooltip_for(cell)


def test_a_closed_group_still_counts_every_stored_member(strip, tmp_path):
    """Nothing behind a closed chip is open, so each stored path counts for
    one. Counting open entries alone would read "0 images" and make the chip
    look like it had nothing worth clicking."""
    a = tmp_path / "a.png"
    b = tmp_path / "b.png"
    docset = DocumentSet()
    groups = DocumentGroups()
    groups.add("Imps", paths=[a, b])
    strip.refresh(docset, None, False, groups=groups)
    cell = next(iter(strip._content._cell_rects()))
    assert "2 images" in strip._content._tooltip_for(cell)


def test_an_untitled_documents_tooltip_says_untitled(strip):
    docset = DocumentSet()
    docset.insert(OpenDocument(document=_document(), path=None))
    strip.refresh(docset, None, False)
    cell = next(iter(strip._content._cell_rects()))
    assert strip._content._tooltip_for(cell) == "Untitled"


# ----------------------------------------------------------------------
# Drag-to-reorder
# ----------------------------------------------------------------------


def _n_entries(count: int):
    docset = DocumentSet()
    entries = [OpenDocument(document=_document(fill=index + 1)) for index in range(count)]
    for entry in entries:
        docset.insert(entry)
    return docset, entries


def _wire_reorder(strip, docset) -> list:
    """Apply every emitted reorder to `docset`, so a test can assert on the
    resulting order rather than on the signal's arguments alone. Two-item
    orders are avoided throughout below: they cannot tell "moved to the
    front" apart from "reversed" or "swapped".
    """
    emitted = []

    def apply(uids, before_uid):
        emitted.append((list(uids), before_uid))
        docset.reorder(uids, before_uid)

    strip.reorderRequested.connect(apply)
    return emitted


def _drag(canvas, from_x, to_x, y=None) -> None:
    """Press, move (twice, so a handler that only acts on the first move is
    not flattered), release."""
    from PyQt5.QtCore import QEvent, QPoint

    if y is None:
        y = CELL_MARGIN + canvas.thumbnail_box // 2
    _send(canvas, QEvent.MouseButtonPress, QPoint(from_x, y))
    _send(canvas, QEvent.MouseMove, QPoint(to_x, y))
    _send(canvas, QEvent.MouseMove, QPoint(to_x, y))
    _send(canvas, QEvent.MouseButtonRelease, QPoint(to_x, y))


def _centre_x(canvas, slot: int) -> int:
    return canvas._movable_cells()[slot].box.center().x()


def test_a_drag_of_one_slot_lands_where_the_indicator_was(strip):
    """Four documents and a full-order assertion: "did it move at all" cannot
    see the off-by-one that the drop-anchor arithmetic can get wrong."""
    docset, entries = _n_entries(4)
    a, b, c, d = entries
    strip.resize(400, 60)
    strip.refresh(docset, None, False)
    emitted = _wire_reorder(strip, docset)
    canvas = strip._content

    _drag(canvas, _centre_x(canvas, 0), _centre_x(canvas, 1) + 1)

    assert emitted == [([a.uid], c.uid)]
    assert list(docset) == [b, a, c, d]


def test_a_drag_ending_on_its_own_origin_slot_changes_nothing(strip):
    docset, entries = _n_entries(4)
    strip.resize(400, 60)
    strip.refresh(docset, None, False)
    emitted = _wire_reorder(strip, docset)
    canvas = strip._content

    origin = _centre_x(canvas, 0)
    _drag(canvas, origin, origin + 12)

    assert emitted == []
    assert list(docset) == entries


def test_a_collapsed_chip_carries_every_open_members_uid(strip, tmp_path):
    """A three-member group with its middle member closed, so "every member"
    and "every *open* member" are distinguishable answers."""
    a, b, c = (tmp_path / f"{name}.png" for name in "abc")
    docset = DocumentSet()
    first = _entry_with_path(a)
    third = _entry_with_path(c)
    docset.insert(first)
    docset.insert(third)
    groups = DocumentGroups()
    groups.add("Imps", paths=[a, b, c])
    groups.set_collapsed("Imps", True)
    strip.resize(400, 60)
    strip.refresh(docset, None, False, groups=groups)

    chip = next(iter(strip._content._cell_rects()))
    assert chip.uids == (first.uid, third.uid)


def test_dragging_a_collapsed_chip_moves_its_whole_run_together(strip, tmp_path):
    """Three open members behind one chip between two loose documents: the
    chip dragged to the end and then back to the front takes all three, in
    their own order, each time."""
    paths = [tmp_path / f"g{index}.png" for index in range(3)]
    docset = DocumentSet()
    loose = [OpenDocument(document=_document()) for _ in range(2)]
    members = [_entry_with_path(path) for path in paths]
    for entry in (loose[0], *members, loose[1]):
        docset.insert(entry)
    groups = DocumentGroups()
    groups.add("Imps", paths=paths)
    groups.set_collapsed("Imps", True)
    strip.resize(500, 60)
    strip.refresh(docset, None, False, groups=groups)
    emitted = _wire_reorder(strip, docset)
    canvas = strip._content
    assert [cell.kind for cell in canvas._movable_cells()] == ["document", "chip", "document"]

    _drag(canvas, _centre_x(canvas, 1), canvas._movable_cells()[2].box.right())
    assert list(docset) == [loose[0], loose[1], *members]

    strip.refresh(docset, None, False, groups=groups)
    _drag(canvas, _centre_x(canvas, 2), 0)
    assert list(docset) == [*members, loose[0], loose[1]]
    member_uids = [entry.uid for entry in members]
    assert emitted == [(member_uids, None), (member_uids, loose[0].uid)]


def test_a_closed_groups_chip_is_not_draggable_and_not_a_drop_anchor(strip, tmp_path):
    closed_member = tmp_path / "z.png"
    docset, entries = _n_entries(3)
    groups = DocumentGroups()
    groups.add("Imps", paths=[closed_member])
    strip.resize(400, 60)
    strip.refresh(docset, None, False, groups=groups)
    canvas = strip._content

    cells = list(canvas._cell_rects())
    assert cells[-1].kind == "chip"
    assert cells[-1].uids == ()
    assert [cell.uids for cell in canvas._movable_cells()] == [
        (entry.uid,) for entry in entries
    ]


def test_a_closed_groups_chip_still_toggles_on_release(strip, tmp_path):
    """A closed group's chip stands for no open document, so its `uids` are
    empty and it can never be dragged. Arming the press on that alone would
    leave it with no release to toggle from, and clicking it would silently
    stop doing anything.
    """
    from PyQt5.QtCore import QEvent

    closed_member = tmp_path / "z.png"
    docset, _entries = _n_entries(2)
    groups = DocumentGroups()
    groups.add("Imps", paths=[closed_member])
    strip.resize(400, 60)
    strip.refresh(docset, None, False, groups=groups)

    toggled = []
    strip.groupToggleRequested.connect(toggled.append)
    chip = list(strip._content._cell_rects())[-1]
    assert chip.uids == ()

    _send(strip._content, QEvent.MouseButtonPress, chip.box.center())
    assert toggled == []
    _send(strip._content, QEvent.MouseButtonRelease, chip.box.center())

    assert toggled == ["Imps"]


@pytest.mark.parametrize("closed", [False, True], ids=["collapsed", "closed"])
def test_a_chip_click_in_the_window_flips_the_groups_collapsed_flag(
    window, tmp_path, closed
):
    """A collapsed group's chip expands, and a closed group's chip still
    toggles, through the window's own wiring rather than a signal spy."""
    from PyQt5.QtCore import QEvent

    from daubed.io import png_doc

    member = tmp_path / "member.png"
    png_doc.save(_document(), member)
    window.document_groups.add("Imps", paths=[member])
    if not closed:
        assert window.load_path(member)
        window.document_groups.set_collapsed("Imps", True)
    window.document_strip.refresh(
        window._docset, window.canvas.compositor, False, groups=window.document_groups
    )
    before = window.document_groups["Imps"].collapsed
    canvas = window.document_strip._content
    chip = next(cell for cell in canvas._cell_rects() if cell.kind == "chip")

    _send(canvas, QEvent.MouseButtonPress, chip.box.center())
    _send(canvas, QEvent.MouseButtonRelease, chip.box.center())

    assert window.document_groups["Imps"].collapsed is (not before)
    assert before is (not closed)


def test_a_grouped_document_cannot_leave_its_own_run(strip, tmp_path):
    """A three-member group in a five-cell strip, dragging the middle member
    hard to the left, with a full-order assertion: a two-member group plus a
    "still contiguous" check cannot tell clamping apart from a swap.
    """
    paths = [tmp_path / f"g{index}.png" for index in range(3)]
    docset = DocumentSet()
    loose = [OpenDocument(document=_document()) for _ in range(2)]
    docset.insert(loose[0])
    docset.insert(loose[1])
    members = [_entry_with_path(path) for path in paths]
    for entry in members:
        docset.insert(entry)
    groups = DocumentGroups()
    groups.add("Imps", paths=paths)
    strip.resize(500, 60)
    strip.refresh(docset, None, False, groups=groups)
    emitted = _wire_reorder(strip, docset)
    canvas = strip._content

    # Slot 3 is the middle member; drag it past the left end of the strip.
    _drag(canvas, _centre_x(canvas, 3), 0)

    assert list(docset) == [loose[0], loose[1], members[1], members[0], members[2]]
    assert emitted == [([members[1].uid], members[0].uid)]


def test_an_ungrouped_document_snaps_to_the_nearer_edge_of_a_group(strip, tmp_path):
    """Both sides asserted, and over a three-member group: a two-member run
    has a single interior slot equidistant from both ends, so a clamp that
    always picks the left edge would pass a two-member test either way.
    """
    paths = [tmp_path / f"g{index}.png" for index in range(3)]
    groups = DocumentGroups()
    groups.add("Imps", paths=paths)

    # Slot 3 is the run's nearer-to-the-start interior slot, slot 4 its
    # nearer-to-the-end one. A second ungrouped cell sits between the dragged
    # one and the run so neither answer collapses into the drag's own origin.
    for aim, expected in ((2, "start"), (3, "end")):
        docset = DocumentSet()
        loose = OpenDocument(document=_document())
        filler = OpenDocument(document=_document())
        members = [_entry_with_path(path) for path in paths]
        docset.insert(loose)
        docset.insert(filler)
        for entry in members:
            docset.insert(entry)
        strip.resize(600, 60)
        strip.refresh(docset, None, False, groups=groups)
        emitted = _wire_reorder(strip, docset)
        canvas = strip._content

        _drag(canvas, _centre_x(canvas, 0), _centre_x(canvas, aim) + 1)

        if expected == "start":
            assert list(docset) == [filler, loose, *members]
        else:
            assert list(docset) == [filler, *members, loose]
        assert len(emitted) == 1
        strip.reorderRequested.disconnect()


def test_a_press_that_never_moves_still_activates(strip):
    """Pins that activation did *not* move to release along with the chip
    toggle: there is no release in this test at all."""
    docset, entries = _n_entries(3)
    strip.resize(400, 60)
    strip.refresh(docset, None, False)
    activated = []
    strip.documentActivated.connect(activated.append)

    _click(strip._content, list(strip._content._cell_rects())[1].box.center())

    assert activated == [1]


def test_a_close_x_press_arms_no_drag(strip):
    from PyQt5.QtCore import QEvent, QPoint

    docset, entries = _n_entries(4)
    strip.resize(400, 60)
    strip.refresh(docset, None, False)
    emitted = _wire_reorder(strip, docset)
    canvas = strip._content

    close_rect = list(canvas._cell_rects())[0].close_rect
    start = close_rect.center()
    _send(canvas, QEvent.MouseButtonPress, start)
    far = QPoint(_centre_x(canvas, 2), start.y())
    _send(canvas, QEvent.MouseMove, far)
    _send(canvas, QEvent.MouseButtonRelease, far)

    assert emitted == []
    assert list(docset) == entries


def test_a_sub_threshold_move_does_not_reorder(strip, qapp):
    """Asserted mid-gesture, before the release.

    "No reorder was emitted" alone cannot see a threshold that never fires: a
    sub-threshold move stays inside the dragged cell's own origin slot, which
    the no-op guard absorbs whether or not the drag was ever promoted. The
    live `_dragging` flag is the only thing that separates the two.
    """
    from PyQt5.QtCore import QEvent, QPoint

    docset, entries = _n_entries(4)
    strip.resize(400, 60)
    strip.refresh(docset, None, False)
    emitted = _wire_reorder(strip, docset)
    canvas = strip._content

    y = CELL_MARGIN + canvas.thumbnail_box // 2
    start = _centre_x(canvas, 0)
    _send(canvas, QEvent.MouseButtonPress, QPoint(start, y))
    _send(canvas, QEvent.MouseMove, QPoint(start + qapp.startDragDistance() - 1, y))
    assert canvas._dragging is False
    _send(canvas, QEvent.MouseButtonRelease, QPoint(start, y))

    assert emitted == []
    assert list(docset) == entries


def test_escape_mid_drag_cancels_and_leaves_the_order_untouched(strip, qapp):
    """Asserts on `_end_drag`'s own observable side effects, the keyboard grab
    among them: under the offscreen platform `keyboardGrabber()` still tracks
    the grab, with a "plugin does not support grabbing the keyboard" warning
    on stderr that is noise rather than a failure.
    """
    from PyQt5.QtCore import QEvent, QPoint
    from PyQt5.QtGui import QKeyEvent
    from PyQt5.QtWidgets import QWidget

    docset, entries = _n_entries(4)
    strip.resize(400, 60)
    strip.refresh(docset, None, False)
    emitted = _wire_reorder(strip, docset)
    canvas = strip._content

    y = CELL_MARGIN + canvas.thumbnail_box // 2
    assert QWidget.keyboardGrabber() is None
    _send(canvas, QEvent.MouseButtonPress, QPoint(_centre_x(canvas, 0), y))
    _send(canvas, QEvent.MouseMove, QPoint(_centre_x(canvas, 2), y))
    assert canvas._dragging is True
    assert QWidget.keyboardGrabber() is canvas

    canvas.keyPressEvent(QKeyEvent(QEvent.KeyPress, Qt.Key_Escape, Qt.NoModifier))

    assert canvas._dragging is False
    assert canvas._drop_slot is None
    assert canvas._auto_scroll.isActive() is False
    assert QWidget.keyboardGrabber() is None

    _send(canvas, QEvent.MouseButtonRelease, QPoint(_centre_x(canvas, 2), y))
    assert emitted == []
    assert list(docset) == entries


def test_hiding_the_strip_mid_drag_ends_the_drag_and_the_next_click_still_works(strip, qapp):
    """The View menu can hide the strip while a drag holds the keyboard. The
    drag ends there, grab and timer included, its release drops nothing, and
    a click after the strip comes back activates as usual.

    Revert: drop the `_end_drag()` call from the canvas's `hideEvent`.
    """
    from PyQt5.QtCore import QEvent, QPoint
    from PyQt5.QtWidgets import QWidget

    docset, entries = _n_entries(4)
    strip.resize(400, 60)
    strip.refresh(docset, None, False)
    strip.show()
    qapp.processEvents()
    emitted = _wire_reorder(strip, docset)
    activated = []
    strip.documentActivated.connect(activated.append)
    canvas = strip._content

    y = CELL_MARGIN + canvas.thumbnail_box // 2
    _send(canvas, QEvent.MouseButtonPress, QPoint(_centre_x(canvas, 0), y))
    _send(canvas, QEvent.MouseMove, QPoint(_centre_x(canvas, 2), y))
    assert canvas._dragging is True and QWidget.keyboardGrabber() is canvas

    strip.hide()
    qapp.processEvents()
    assert canvas._dragging is False
    assert canvas._drop_slot is None
    assert canvas._auto_scroll.isActive() is False
    assert QWidget.keyboardGrabber() is None
    _send(canvas, QEvent.MouseButtonRelease, QPoint(_centre_x(canvas, 2), y))
    assert emitted == []
    assert list(docset) == entries

    strip.show()
    qapp.processEvents()
    activated.clear()
    target = canvas._movable_cells()[3].box.center()
    _send(canvas, QEvent.MouseButtonPress, target)
    _send(canvas, QEvent.MouseButtonRelease, target)
    assert activated == [3]
    assert emitted == []
    assert canvas._dragging is False
    strip.hide()


def test_closing_another_document_mid_drag_still_lands_the_drop(window):
    """The closed one sits after the drop slot, so the slot still means
    "before A" once the strip has renumbered; the dragged cell is found by
    uid, not by the index it had at press."""
    from PyQt5.QtCore import QEvent, QPoint
    from PyQt5.QtWidgets import QWidget

    for _ in range(5):
        window.new_file()
    a, b, c, d, e = list(window._docset)
    canvas = window.document_strip._content
    y = CELL_MARGIN + canvas.thumbnail_box // 2
    aim = QPoint(_centre_x(canvas, 0) - 1, y)
    _send(canvas, QEvent.MouseButtonPress, QPoint(_centre_x(canvas, 4), y))
    _send(canvas, QEvent.MouseMove, aim)
    assert canvas._dragging is True
    assert canvas._drop_slot == 0

    window.close_document(window._docset.index_of(c))
    assert canvas._dragging is True
    _send(canvas, QEvent.MouseButtonRelease, aim)

    assert list(window._docset) == [e, a, b, d]
    assert QWidget.keyboardGrabber() is None


def test_closing_the_dragged_document_mid_drag_drops_nothing(window):
    from PyQt5.QtCore import QEvent, QPoint
    from PyQt5.QtWidgets import QWidget

    for _ in range(4):
        window.new_file()
    a, b, c, d = list(window._docset)
    emitted = []
    window.document_strip.reorderRequested.connect(
        lambda uids, before: emitted.append((list(uids), before))
    )
    canvas = window.document_strip._content
    y = CELL_MARGIN + canvas.thumbnail_box // 2
    aim = QPoint(_centre_x(canvas, 0) - 1, y)
    _send(canvas, QEvent.MouseButtonPress, QPoint(_centre_x(canvas, 2), y))
    _send(canvas, QEvent.MouseMove, aim)
    assert canvas._dragging is True

    window.close_document(window._docset.index_of(c))
    _send(canvas, QEvent.MouseButtonRelease, aim)

    assert emitted == []
    assert list(window._docset) == [a, b, d]
    assert canvas._dragging is False
    assert QWidget.keyboardGrabber() is None


@pytest.mark.parametrize("trailing_loose", [False, True])
def test_closing_a_dragged_group_member_mid_drag_paints_no_indicator(
    strip, tmp_path, trailing_loose
):
    """A grouped cell gone from the strip has no run to be held inside, and
    clamping against its empty span parked the indicator at slot 0 or -1, a
    gutter the drop was never going to land in. Both shapes are covered: the
    group last in the strip (slot 0) and a loose cell after it (slot -1).

    Revert: drop the empty-span `_end_drag()` from `_StripCanvas.refresh`.
    """
    from PyQt5.QtCore import QEvent, QPoint
    from PyQt5.QtWidgets import QWidget

    paths = [tmp_path / f"g{index}.png" for index in range(3)]
    docset = DocumentSet()
    loose = [OpenDocument(document=_document()) for _ in range(2)]
    members = [_entry_with_path(path) for path in paths]
    order = [loose[0], *members, loose[1]] if trailing_loose else [*loose, *members]
    for entry in order:
        docset.insert(entry)
    groups = DocumentGroups()
    groups.add("Imps", paths=paths)
    strip.resize(600, 60)
    strip.refresh(docset, None, False, groups=groups)
    emitted = _wire_reorder(strip, docset)
    canvas = strip._content
    canvas.resize(canvas.sizeHint())
    highlight = canvas.palette().color(QPalette.Highlight).rgb() & 0xFFFFFF

    def indicator_columns():
        # The outermost margin row, above even the active cell's thick frame.
        image = rendered(canvas)
        return {
            x
            for x in range(image.width())
            if image.pixel(x, 0) & 0xFFFFFF == highlight
        }

    dragged = members[1]
    y = CELL_MARGIN + canvas.thumbnail_box // 2
    press = canvas._movable_cells()[docset.index_of(dragged)].box.center()
    _send(canvas, QEvent.MouseButtonPress, press)
    _send(canvas, QEvent.MouseMove, QPoint(press.x() + 40, y))
    assert canvas._dragging is True
    assert indicator_columns(), "the live drag drew no indicator to begin with"

    docset.remove_at(docset.index_of(dragged))
    strip.refresh(docset, None, False, groups=groups)
    assert indicator_columns() == set()
    _send(canvas, QEvent.MouseMove, QPoint(press.x() + 41, y))
    assert indicator_columns() == set()
    assert QWidget.keyboardGrabber() is None

    _send(canvas, QEvent.MouseButtonRelease, QPoint(press.x() + 41, y))
    assert emitted == []
    assert canvas._dragging is False


def _drag_render(strip, docset, slot: int):
    """Render the canvas with a drag live at `slot`, without releasing it."""
    from PyQt5.QtCore import QEvent, QPoint

    canvas = strip._content
    y = CELL_MARGIN + canvas.thumbnail_box // 2
    _send(canvas, QEvent.MouseButtonPress, QPoint(_centre_x(canvas, 0), y))
    _send(canvas, QEvent.MouseMove, QPoint(_centre_x(canvas, slot) - 1, y))
    assert canvas._drop_slot == slot
    image = rendered(canvas)
    canvas._end_drag()
    return image


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_the_drop_indicator_is_drawn_and_is_not_a_group_bracket(strip, qapp, theme):
    """Measured on pixels, not eyeballed: the indicator must be highlight-
    coloured, and must put ink in the margin rows above the cells that a
    bracket (exactly the cell's own height) never reaches.
    """
    from daubed.ui.theme import apply_theme

    apply_theme(qapp, theme)
    docset, entries = _n_entries(4)
    docset.activate(2)
    strip.resize(400, 60)
    strip.refresh(docset, None, False)
    canvas = strip._content
    canvas.resize(canvas.sizeHint())
    highlight = canvas.palette().color(QPalette.Highlight).rgb()
    bracket = canvas.palette().mid().color().rgb()
    assert highlight != bracket

    image = _drag_render(strip, docset, 2)

    x = canvas._drop_indicator_x(canvas._movable_cells(), 2)
    column = [image.pixel(x, y) & 0xFFFFFF for y in range(image.height())]
    assert set(column) == {highlight & 0xFFFFFF}, "the active frame obscured the indicator"
    # Rows a bracket never touches: it spans CELL_MARGIN..CELL_MARGIN + box.
    above = column[:CELL_MARGIN]
    assert (highlight & 0xFFFFFF) in above, "the indicator stopped at bracket height"


def test_the_drop_indicator_eats_no_thumbnail_pixel(strip):
    docset, entries = _n_entries(4)
    strip.resize(400, 60)
    strip.refresh(docset, None, False)
    canvas = strip._content
    canvas.resize(canvas.sizeHint())

    resting = rendered(canvas)
    dragging = _drag_render(strip, docset, 2)

    box = canvas._movable_cells()[2].box
    interior = box.adjusted(1, 1, -1, -1)
    for y in range(interior.top(), interior.bottom() + 1):
        for x in range(interior.left(), interior.right() + 1):
            assert resting.pixel(x, y) == dragging.pixel(x, y), (x, y)


def test_auto_scroll_recomputes_the_slot_from_the_live_cursor(strip, monkeypatch):
    """The pointer is stationary while auto-scrolling, so a tick that reused
    the last move event's position would freeze the indicator on one slot
    while the content slid past underneath it."""
    from PyQt5.QtCore import QEvent, QPoint

    docset, entries = _n_entries(6)
    strip.resize(200, 60)
    strip.refresh(docset, None, False)
    canvas = strip._content
    canvas.resize(canvas.sizeHint())

    y = CELL_MARGIN + canvas.thumbnail_box // 2
    _send(canvas, QEvent.MouseButtonPress, QPoint(_centre_x(canvas, 0), y))
    _send(canvas, QEvent.MouseMove, QPoint(_centre_x(canvas, 1) + 1, y))
    before = canvas._drop_slot

    # No further mouse event is delivered: only the cursor "moves".
    monkeypatch.setattr(
        canvas, "mapFromGlobal", lambda _global: QPoint(_centre_x(canvas, 4) + 1, y)
    )
    canvas._auto_scroll_dx = AUTO_SCROLL_STEP
    canvas._auto_scroll_tick()

    assert before == 2
    assert canvas._drop_slot == 5
    canvas._end_drag()


def test_a_drag_held_in_either_edge_band_starts_scrolling_that_way(strip, qapp):
    """From real move events over an overflowing strip: inside the right
    band the timer starts scrolling right, the middle stops it, the left band
    scrolls left, and the band is `AUTO_SCROLL_BAND` wide on each side."""
    from PyQt5.QtCore import QEvent, QPoint

    from daubed.ui.document_strip import AUTO_SCROLL_BAND

    docset, _entries = _n_entries(8)
    strip.resize(220, 60)
    strip.refresh(docset, None, False)
    strip.show()
    qapp.processEvents()
    canvas = strip._content
    bar = strip._scroll.horizontalScrollBar()
    assert bar.maximum() > 0
    bar.setValue(bar.maximum() // 2)
    qapp.processEvents()

    y = CELL_MARGIN + canvas.thumbnail_box // 2
    view = strip._viewport_rect()
    press = min(
        (cell.box.center() for cell in canvas._movable_cells()),
        key=lambda centre: abs(centre.x() - view.center().x()),
    )
    assert view.left() + AUTO_SCROLL_BAND < press.x() < view.right() - AUTO_SCROLL_BAND
    _send(canvas, QEvent.MouseButtonPress, QPoint(press.x(), y))

    def move_to(x):
        _send(canvas, QEvent.MouseMove, QPoint(x, y))
        return canvas._auto_scroll_dx, canvas._auto_scroll.isActive()

    try:
        assert move_to(view.right() - AUTO_SCROLL_BAND + 1) == (AUTO_SCROLL_STEP, True)
        assert canvas._dragging is True
        assert move_to(view.center().x()) == (0, False)
        assert move_to(view.right() - AUTO_SCROLL_BAND) == (0, False)
        assert move_to(view.left() + AUTO_SCROLL_BAND - 1) == (-AUTO_SCROLL_STEP, True)
        assert move_to(view.left() + AUTO_SCROLL_BAND) == (0, False)

        move_to(view.left())
        start = bar.value()
        canvas._auto_scroll_tick()
        assert bar.value() == start - AUTO_SCROLL_STEP
    finally:
        _send(canvas, QEvent.MouseButtonRelease, QPoint(view.center().x(), y))
        strip.hide()
    assert canvas._auto_scroll.isActive() is False


# Controls: forwarding every modifier again turns the Ctrl case red; dropping
# the modifiers before forwarding turns the Shift case red.
@pytest.mark.parametrize(
    "modifiers, angle, moves",
    [
        (Qt.NoModifier, (0, -120), "step"),
        (Qt.ShiftModifier, (0, -120), "page"),
        (Qt.NoModifier, (-120, 0), "step"),
        (Qt.ControlModifier, (0, -120), "none"),
    ],
    ids=["plain", "shift", "horizontal", "ctrl"],
)
def test_a_wheel_over_a_thumbnail_scrolls_the_strip_sideways(
    strip, qapp, modifiers, angle, moves
):
    """Delivered to a thumbnail cell, not the scrollbar. A synthesized wheel
    event does not propagate to the cell's parents, so this drives the
    cell's own handling: before it existed, a vertical delta reached only the
    strip's inert vertical scrollbar and moved nothing. Shift pages, a plain
    notch moves less than a page, and Ctrl is left to propagate, since a
    scrollbar would page on it too."""
    from PyQt5.QtCore import QPoint
    from PyQt5.QtGui import QWheelEvent

    docset, _entries = _n_entries(8)
    strip.resize(220, 80)
    strip.refresh(docset, None, False)
    strip.show()
    qapp.processEvents()
    canvas = strip._content
    bar = strip._scroll.horizontalScrollBar()
    assert bar.maximum() > 0
    assert bar.value() == 0

    centre = canvas._movable_cells()[1].box.center()
    event = QWheelEvent(
        QPointF(centre),
        QPointF(canvas.mapToGlobal(centre)),
        QPoint(),
        QPoint(*angle),
        Qt.NoButton,
        modifiers,
        Qt.NoScrollPhase,
        False,
    )
    page = min(bar.pageStep(), bar.maximum())
    assert page > 3 * bar.singleStep()
    try:
        qapp.sendEvent(canvas, event)
        if moves == "page":
            assert bar.value() == page
        elif moves == "step":
            assert 0 < bar.value() < page
        else:
            assert bar.value() == 0
        assert event.isAccepted() is (moves != "none")
    finally:
        strip.hide()


def test_legal_slot_holds_a_grouped_cell_inside_its_run():
    names = [None, "Imps", "Imps", "Imps", None]
    assert legal_slot(0, names, "Imps", (2, 3)) == 1
    assert legal_slot(5, names, "Imps", (2, 3)) == 4
    assert legal_slot(3, names, "Imps", (2, 3)) == 3


def test_legal_slot_snaps_an_ungrouped_cell_to_the_nearer_run_edge():
    names = ["Imps", "Imps", "Imps", None]
    assert legal_slot(1, names, None, (3, 4)) == 0
    assert legal_slot(2, names, None, (3, 4)) == 3


# ----------------------------------------------------------------------
# Right-click reporting: which cell, and where on screen
# ----------------------------------------------------------------------


def _right_click(widget, pos):
    """Deliver a context-menu event and hand it back, so a test can read
    whether the handler accepted it or let it through to the toolbar."""
    from PyQt5.QtGui import QContextMenuEvent

    event = QContextMenuEvent(
        QContextMenuEvent.Mouse, pos, widget.mapToGlobal(pos)
    )
    widget.contextMenuEvent(event)
    return event


def _wire_menus(strip):
    documents, groups = [], []
    strip.documentMenuRequested.connect(
        lambda uid, pos: documents.append(uid)
    )
    strip.groupMenuRequested.connect(lambda name, pos: groups.append(name))
    return documents, groups


def test_a_right_click_on_a_thumbnail_reports_the_entrys_uid(strip):
    """The uid, not the index: a menu outlives the moment it was built and
    several of its own commands reorder the set underneath it."""
    docset, first, second = _two_entries()
    strip.resize(300, 60)
    strip.refresh(docset, None, False)
    documents, groups = _wire_menus(strip)

    cells = list(strip._content._cell_rects())
    _right_click(strip._content, cells[1].box.center())

    assert documents == [second.uid]
    assert groups == []


def test_a_right_click_on_a_chip_reports_the_group_never_the_document(strip, tmp_path):
    """A chip's `entry` is `None` and its `index` is -1, so a handler that
    read either before dispatching on `kind` would raise out of an event
    handler for a click on an ordinary chip."""
    closed_member = tmp_path / "z.png"
    docset, entries = _n_entries(2)
    groups_model = DocumentGroups()
    groups_model.add("Imps", paths=[closed_member])
    strip.resize(400, 60)
    strip.refresh(docset, None, False, groups=groups_model)
    documents, groups = _wire_menus(strip)

    chip = list(strip._content._cell_rects())[-1]
    assert chip.kind == "chip"
    _right_click(strip._content, chip.box.center())

    assert groups == ["Imps"]
    assert documents == []


def test_a_right_click_reports_the_pointer_in_screen_coordinates(strip):
    """The canvas sits inside a `QScrollArea`, so its own coordinates are not
    the screen's and a menu popped at the local position lands elsewhere."""
    docset, first, second = _two_entries()
    strip.resize(300, 60)
    strip.refresh(docset, None, False)
    seen = []
    strip.documentMenuRequested.connect(lambda uid, pos: seen.append(pos))

    canvas = strip._content
    local = next(iter(canvas._cell_rects())).box.center()
    _right_click(canvas, local)

    assert seen == [canvas.mapToGlobal(local)]


def test_a_right_click_past_the_last_cell_reports_nothing_and_lets_it_through(strip):
    """Two halves, and the second is the one with teeth: no signal, *and* the
    event goes back unaccepted so it reaches the toolbar behind the strip and
    the window's own show/hide-toolbars menu appears. Swallowing it would
    leave a right click on empty strip area doing nothing at all.
    """
    from PyQt5.QtCore import QPoint

    docset, first, second = _two_entries()
    strip.resize(300, 60)
    strip.refresh(docset, None, False)
    documents, groups = _wire_menus(strip)

    canvas = strip._content
    cells = list(canvas._cell_rects())
    past_last = QPoint(cells[-1].box.right() + CELL_MARGIN + 20, cells[-1].box.center().y())
    empty = _right_click(canvas, past_last)
    on_a_cell = _right_click(canvas, cells[0].box.center())

    assert documents == [first.uid]
    assert groups == []
    assert empty.isAccepted() is False
    assert on_a_cell.isAccepted() is True


def test_a_marker_nothing_can_clear_keeps_the_best_it_saw(qapp):
    """Window and Button far apart, so no lightness reaches 3:1 on both, and
    ending at the extreme would be worse on `Button` than starting out."""
    palette = QPalette()
    palette.setColor(QPalette.Window, QColor("#202020"))
    palette.setColor(QPalette.Button, QColor("#c0c0c0"))
    palette.setColor(QPalette.Highlight, QColor("#2a6ea6"))
    start = QColor("#2a6ea6")

    def lower(colour):
        return min(
            contrast_ratio(colour, palette.color(role))
            for role in (QPalette.Window, QPalette.Button)
        )

    marker = active_marker_colour(palette)
    assert lower(marker) < 3.0
    assert lower(marker) >= lower(start)


def test_hovering_a_badge_says_what_it_does_rather_than_the_path(strip, tmp_path):
    a = tmp_path / "a.png"
    document = _document()
    docset = DocumentSet()
    docset.insert(OpenDocument(document=document, path=a))
    commands.add_layer(document, Layer(pixels=np.zeros((6, 8), np.uint8), name="L2"))
    strip.resize(300, 60)
    strip.refresh(docset, DocumentCompositor(document), False)
    canvas = strip._content
    cell = next(iter(canvas._cell_rects()))
    assert canvas._tooltip_for(cell, cell.close_rect.center()) == "Close a.png"
    dot = canvas._dirty_dot_rect(cell.box).center()
    assert canvas._tooltip_for(cell, dot) == f"Unsaved changes: {a}"
    assert canvas._tooltip_for(cell, cell.box.center()) == str(a)


def test_hovering_a_chips_close_badge_says_it_closes_the_open_members(strip, tmp_path):
    a = tmp_path / "a.png"
    docset = DocumentSet()
    docset.insert(_entry_with_path(a))
    groups = DocumentGroups()
    groups.add("Imps", paths=[a])
    groups.set_collapsed("Imps", True)
    strip.refresh(docset, None, False, groups=groups)
    cell = next(iter(strip._content._cell_rects()))
    assert strip._content._tooltip_for(cell, cell.close_rect.center()) == (
        "Close every open image in Imps"
    )


def test_a_closed_chips_close_badge_says_nothing_is_open(strip, tmp_path):
    groups = DocumentGroups()
    groups.add("Imps", paths=[tmp_path / "a.png"])
    strip.refresh(DocumentSet(), None, False, groups=groups)
    cell = next(iter(strip._content._cell_rects()))
    assert strip._content._tooltip_for(cell, cell.close_rect.center()) == (
        "Nothing in Imps is open"
    )


def test_a_collapsed_chips_unsaved_dot_says_a_member_has_changes(strip, tmp_path):
    a = tmp_path / "a.png"
    document = _document()
    docset = DocumentSet()
    docset.insert(OpenDocument(document=document, path=a))
    commands.add_layer(document, Layer(pixels=np.zeros((6, 8), np.uint8), name="L2"))
    groups = DocumentGroups()
    groups.add("Imps", paths=[a])
    groups.set_collapsed("Imps", True)
    strip.refresh(docset, None, False, groups=groups)
    canvas = strip._content
    cell = next(iter(canvas._cell_rects()))
    dot = canvas._dirty_dot_rect(cell.box).center()
    assert canvas._tooltip_for(cell, dot) == "Unsaved changes in an image in Imps"
