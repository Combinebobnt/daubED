"""Regions from This Image: the Recolour Wizard's list of the colour groups
an image holds, each added as a region fitted to the colours it covers.

**The groups are `colour_words.census`'s**, families split into dark,
plain and light tiers, so "Dark reds" here is the same group Pick from
Image fits and names. On an indexed image the palette's ramps (runs of
entries of one family) are offered too, as Palette indices regions.

**Ticking a family unticks its tiers and ticking a tier its family**, so
one add never makes a family and its tier two regions over the same
colours. A ramp is a set of palette entries, not a census group, and is
not linked to the families it names.

**The dialog edits nothing.** It shows a candidate's reach on the canvas
through the wizard's `outline` and returns regions; the wizard adds them as
one undoable edit. In its choose-one form it returns one group instead, for
a caller that wants a group to act on rather than regions to add.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QColor, QIcon, QPainter, QPixmap
from PyQt5.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
)

from daubed.core import colour_words
from daubed.core.colour_words import Node
from daubed.core.palette_ops import ANY_BAND
from daubed.core.recolour_regions import KIND_INDICES, Region
from daubed.core.target_solve import Samples
from daubed.ui.dialog_help import install_help_button

TITLE = "Regions from This Image"

#: A group under this share of the image is left out of the list.
SMALLEST_SHARE = 0.01

DETAIL_FAMILIES = "Families"
DETAIL_TIERS = "Families, split by light and dark"
RAMPS_GROUP = "Palette ramps"
REST_HAS_ONE = "The recipe already has an Everything else region."
TICK_GUIDE = "The selected row is outlined on the image. Tick the ones to add."
CHOOSE_GUIDE = "The selected row is outlined on the image."
USE_GROUP = "Use This Group"

HELP_PAGE = "09-changing-the-whole-image"
HELP_FIND = "Regions from This Image"
HELP = (
    ("Detail", "List whole colour families, or split each into dark, plain and light."),
    ("Colours", "The colour groups this image holds, largest first. Each one becomes a "
     "region fitted to the colours it covers, named after them."),
    ("Share", "How much of the image the group covers."),
    ("Reach", "The hue, saturation and lightness the fitted region takes in, and any "
     "other group it also reaches."),
    (RAMPS_GROUP, "On an indexed image: runs of palette entries of one colour family, each "
     "added as a Palette indices region."),
    ("Also add Everything else", "Add a region for whatever the others leave."),
)

_ROLE = Qt.UserRole


@dataclass(frozen=True)
class Candidate:
    """One group the dialog lists: a census node, or a palette ramp
    `(first, last, families)` on an indexed image."""

    label: str
    share: float
    node: Node | None = None
    ramp: tuple[int, int, str] | None = None

    @property
    def key(self):
        return self.ramp if self.node is None else (self.node.family, self.node.tier)


def ramp_label(ramp) -> str:
    first, last, families = ramp
    return f"{families[0].upper()}{families[1:]} {first} to {last}"


def _figure(value) -> str:
    return f"{round(float(value), 1):g}"


def reach_words(region: Region, also: tuple = ()) -> str:
    """A Colour range or Palette indices region's reach in words, lower case:
    "hue 348 to 12, saturation 26 to 66, lightness 0 to 35"."""
    if region.kind == KIND_INDICES:
        return f"{region.last_index - region.first_index + 1} palette entries"
    hue = region.hue
    parts = ["any hue" if hue is None else
             f"hue {_figure(hue.core_start)} to {_figure(hue.core_end)}"]
    for name in ("saturation", "lightness"):
        band = getattr(region, name)
        if band != ANY_BAND:
            parts.append(f"{name} {_figure(band.low)} to {_figure(band.high)}")
    words = ", ".join(parts)
    if also:
        words += "; also reaches some " + " and ".join(
            colour_words.label(f, t).lower() for f, t in also[:2])
    return words


def _swatch(colours) -> QIcon:
    """A square swatch of one colour, or striped across several (a ramp)."""
    size = 14
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.transparent)
    painter = QPainter(pixmap)
    edges = np.linspace(0, size, len(colours) + 1).round().astype(int)
    for colour, left, right in zip(colours, edges[:-1], edges[1:], strict=True):
        if right > left:
            painter.fillRect(left, 0, right - left, size, QColor(*colour[:3]))
    painter.setPen(QColor(0, 0, 0, 96))
    painter.drawRect(0, 0, size - 1, size - 1)
    painter.end()
    return QIcon(pixmap)


class RegionPicker(QDialog):
    """List `samples`' colour groups, and on an indexed image `palette`'s
    ramps given its per-index `counts`. `reach(region)` returns what a
    region reaches as `RegionRunner.reach_of` does, and `outline(weights)`
    shows it on the canvas; the caller puts its own outline back on close."""

    def __init__(
        self,
        parent,
        samples: Samples,
        *,
        palette=None,
        counts=None,
        reach: Callable | None = None,
        outline: Callable | None = None,
        has_rest: bool = False,
        choose_one: bool = False,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(TITLE)
        self.setModal(True)
        self._samples = samples
        self._palette = palette
        self._reach = reach
        self._outline = outline
        self._choose_one = choose_one
        self._fits: dict = {}
        self._ticked: set = set()
        self._census = colour_words.census(samples)
        self._ramps = ()
        self._ramp_share = {}
        # The choose-one form returns a colour group, which a ramp is not.
        if palette is not None and counts is not None and len(counts) and not choose_one:
            counts = np.asarray(counts, dtype=np.float64)[:len(palette)]
            self._ramps = colour_words.ramps(palette, counts)
            opaque = np.asarray(palette.entries)[:len(counts), 3] > 0
            total = float(counts[opaque].sum()) or 1.0
            self._ramp_share = {r: float(counts[r[0]:r[1] + 1].sum()) / total
                                for r in self._ramps}

        self.detail = QComboBox()
        self.detail.addItems([DETAIL_FAMILIES, DETAIL_TIERS])
        self.detail.setCurrentIndex(1)
        self.detail.currentIndexChanged.connect(lambda _i: self._fill())
        detail_row = QHBoxLayout()
        detail_row.addWidget(QLabel("&Detail"))
        detail_row.itemAt(0).widget().setBuddy(self.detail)
        detail_row.addWidget(self.detail, 1)

        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(["Colours", "Share", "Reach"])
        self.tree.setRootIsDecorated(True)
        header = self.tree.header()
        header.setStretchLastSection(True)
        header.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.tree.itemChanged.connect(self._item_changed)
        self.tree.currentItemChanged.connect(self._current_changed)
        self.tree.itemDoubleClicked.connect(self._double_clicked)

        self.guide = QLabel(CHOOSE_GUIDE if choose_one else TICK_GUIDE)
        self.guide.setWordWrap(True)
        self.rest_box = QCheckBox("Also add &Everything else")
        self.rest_box.setEnabled(not has_rest)
        self.rest_box.setToolTip(REST_HAS_ONE if has_rest else "")
        self.rest_box.setVisible(not choose_one)
        self.rest_box.toggled.connect(lambda _on: self._sync_button())

        self.buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        install_help_button(
            self, self.buttons, HELP, title=TITLE,
            summary="Add regions for the colour groups this image holds.",
            page=HELP_PAGE, find=HELP_FIND,
        )

        layout = QVBoxLayout(self)
        layout.addLayout(detail_row)
        layout.addWidget(self.tree, 1)
        layout.addWidget(self.guide)
        layout.addWidget(self.rest_box)
        layout.addWidget(self.buttons)
        self.resize(560, 470)
        self._fill()

    # The list

    def _candidates(self):
        """`(candidate, children)` per top-level row, in display order."""
        split = self.detail.currentIndex() == 1
        rows = []
        for node in self._census:
            if node.share < SMALLEST_SHARE:
                continue
            children = ()
            if split:
                children = tuple(Candidate(c.label, c.share, node=c) for c in node.children
                                 if c.share >= SMALLEST_SHARE)
            rows.append((Candidate(node.label, node.share, node=node), children))
        return rows

    def _ramp_candidates(self):
        return [Candidate(ramp_label(r), self._ramp_share.get(r, 0.0), ramp=r)
                for r in self._ramps]

    def _make_item(self, parent, candidate):
        item = QTreeWidgetItem(parent, [candidate.label, f"{candidate.share:.0%}"])
        item.setData(0, _ROLE, candidate)
        if candidate.node is not None:
            item.setIcon(0, _swatch([candidate.node.colour]))
        else:
            first, last, _ = candidate.ramp
            item.setIcon(0, _swatch(np.asarray(self._palette.entries)[first:last + 1]))
        if not self._choose_one:
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(0, Qt.Checked if candidate.key in self._ticked else Qt.Unchecked)
            if candidate.key in self._ticked:
                self._fill_reach(item)
        return item

    def _fill(self):
        current = self.chosen()
        self.tree.blockSignals(True)
        self.tree.clear()
        shown = set()
        for candidate, children in self._candidates():
            item = self._make_item(self.tree, candidate)
            shown.add(candidate.key)
            for child in children:
                self._make_item(item, child)
                shown.add(child.key)
            item.setExpanded(True)
        ramps = self._ramp_candidates()
        if ramps:
            group = QTreeWidgetItem(self.tree, [RAMPS_GROUP])
            group.setFlags(group.flags() & ~Qt.ItemIsUserCheckable)
            for candidate in ramps:
                self._make_item(group, candidate)
                shown.add(candidate.key)
            group.setExpanded(True)
        # A tier hidden by Families only is not added unseen.
        self._ticked &= shown
        self.tree.blockSignals(False)
        # Keep the selected row, or let go of its outline when Detail hid it.
        again = [i for i in self._items()
                 if current is not None and i.data(0, _ROLE).key == current.key]
        if again:
            self.tree.setCurrentItem(again[0])
        elif current is not None:
            self._current_changed(None, None)
        self._sync_button()

    def _items(self):
        found = []

        def walk(item):
            for i in range(item.childCount()):
                child = item.child(i)
                if isinstance(child.data(0, _ROLE), Candidate):
                    found.append(child)
                walk(child)

        walk(self.tree.invisibleRootItem())
        return found

    # Fitting

    def region_of(self, candidate: Candidate) -> Region:
        """The named region `candidate` becomes: fitted to its colours, Pick
        from Image's fixed band round a group of one colour, or the ramp's
        Palette indices."""
        if candidate.ramp is not None:
            first, last, _ = candidate.ramp
            return Region(KIND_INDICES, first_index=first, last_index=last, name=candidate.label)
        return replace(self._fit(candidate)[0], name=candidate.label)

    def _fit(self, candidate):
        key = candidate.key
        if key not in self._fits:
            fit = colour_words.fitted(candidate.node, self._samples)
            if fit is None:
                self._fits[key] = (colour_words.picked_band(candidate.node.colour), ())
            else:
                self._fits[key] = (fit.region, fit.also_reaches)
        return self._fits[key]

    def _fill_reach(self, item):
        candidate = item.data(0, _ROLE)
        if candidate.ramp is not None:
            item.setText(2, reach_words(self.region_of(candidate)))
        else:
            item.setText(2, reach_words(*self._fit(candidate)))
        item.setToolTip(2, item.text(2))

    # Ticks and selection

    def _item_changed(self, item, column):
        candidate = item.data(0, _ROLE)
        if column != 0 or not isinstance(candidate, Candidate):
            return
        if item.checkState(0) != Qt.Checked:
            self._ticked.discard(candidate.key)
            self._sync_button()
            return
        self._ticked.add(candidate.key)
        self.tree.blockSignals(True)
        others = [item.child(i) for i in range(item.childCount())]
        parent = item.parent()
        if parent is not None and isinstance(parent.data(0, _ROLE), Candidate):
            others.append(parent)
        for other in others:
            other.setCheckState(0, Qt.Unchecked)
            self._ticked.discard(other.data(0, _ROLE).key)
        self._fill_reach(item)
        self.tree.blockSignals(False)
        self._sync_button()

    def _current_changed(self, item, _previous):
        candidate = item.data(0, _ROLE) if item is not None else None
        weights = None
        if isinstance(candidate, Candidate):
            self.tree.blockSignals(True)
            self._fill_reach(item)
            self.tree.blockSignals(False)
            if self._reach is not None:
                # Full-image coverage: a moment on a large truecolour layer.
                QApplication.setOverrideCursor(Qt.WaitCursor)
                try:
                    weights = self._reach(self.region_of(candidate))
                finally:
                    QApplication.restoreOverrideCursor()
        if self._outline is not None:
            self._outline(weights)
        self._sync_button()

    def _double_clicked(self, item, _column):
        if self._choose_one and isinstance(item.data(0, _ROLE), Candidate):
            self.accept()

    def _sync_button(self):
        ok = self.buttons.button(QDialogButtonBox.Ok)
        if self._choose_one:
            ok.setText(USE_GROUP)
            ok.setEnabled(self.chosen() is not None)
        else:
            # Everything else counts, so the button and Undo's label agree.
            count = len(self.ticked()) + self.add_rest
            ok.setText(f"Add {count} Region" + ("" if count == 1 else "s"))
            ok.setEnabled(count > 0)

    # Results

    def ticked(self) -> list[Candidate]:
        """The ticked groups, in list order."""
        return [item.data(0, _ROLE) for item in self._items()
                if item.checkState(0) == Qt.Checked]

    def regions(self) -> list[Region]:
        """The regions the ticked groups become, in list order."""
        return [self.region_of(candidate) for candidate in self.ticked()]

    @property
    def add_rest(self) -> bool:
        return self.rest_box.isEnabled() and self.rest_box.isChecked()

    def chosen(self) -> Candidate | None:
        """The selected group, in the choose-one form."""
        item = self.tree.currentItem()
        candidate = item.data(0, _ROLE) if item is not None else None
        return candidate if isinstance(candidate, Candidate) else None


__all__ = ["Candidate", "RegionPicker", "reach_words"]
