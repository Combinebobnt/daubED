"""The `View > Tiling > Tiling Settings...` dialog: the tiling lattice's intervals,
row shift, copy counts and anchor.

The Offset dialog's shape, a `QFormLayout` of spin boxes over a button box,
plus one live line saying how many copies the active tool would make. That
line is the reason the dialog needs the image size and the brush at all: a
copy limit is the one way these numbers can make painting stop, and a user
who picks interval 1 should learn it here rather than from a press that
paints nothing. A stroke counts a dab's copies against `MAX_SYMMETRY_COPIES`
at its brush size, the Fill counts a click's against `MAX_FILL_SEEDS`, and
the tools that build one mask (Shapes, Line/Curve, Text, Gradient) have no
limit to report.

**An interval of 0 means the image's own size**, shown as "Image width" /
"Image height", and maps to None on `Symmetry`, which refuses an interval
below 1: None is what follows the image when it is resized or another
document is shown, where a number typed equal to today's width would not.

**A copy count of 0 means unlimited**, shown as "Unlimited", and maps to None
for the same reason: `Symmetry` refuses a count below 1. Named "Copies"
rather than "Repeats" because the Gradient has a Repeat option of its own and
ignores these counts.
"""

from __future__ import annotations

from dataclasses import replace

from PyQt5.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLabel,
    QSpinBox,
    QVBoxLayout,
)

from daubed.core.geometry import (
    MAX_FILL_SEEDS,
    MAX_SYMMETRY_COPIES,
    LatticeAnchor,
    Size,
    Symmetry,
)
from daubed.ui.dialog_layout import grow_to_fit

#: Spin box ceiling for an interval or a shift. Far past any image this
#: program makes, so it never clamps a value that means something.
MAX_TILING_FIELD = 99999

#: What the copies line counts, the dialog's `limit`: a stroke's dabs, the
#: Fill's seeds, or nothing, for a tool that repeats with no limit.
LIMIT_DAB = "dab"
LIMIT_FILL = "fill"
NO_LIMIT = "none"

#: The copies line while No Overpainting is ticked, in place of a count.
NO_OVERPAINT_TEXT = "No Overpainting is on: painting makes no copies."


def edge_wraps(symmetry: Symmetry, size: Size) -> tuple[bool, bool]:
    """Per axis, whether nothing stops that pair of edges wrapping: the axis
    is untiled, there is no image, or the lattice glues it."""
    glued = symmetry.glued(size)
    tiled = (symmetry.tile_horizontal, symmetry.tile_vertical)
    return tuple(not on or size.is_empty or ok for on, ok in zip(tiled, glued))


def edge_wrap_note(symmetry: Symmetry, size: Size, axes: tuple[bool, bool]) -> str:
    """One sentence per axis named in `axes` (left/right, top/bottom) whose
    edges `symmetry` stops wrapping on a `size` image, saying which number is
    why; empty when none of them is. Consequence first: the status bar clips
    from the tail."""
    wraps = edge_wraps(symmetry, size)
    px, py = symmetry.periods(size)
    sentences = []
    if axes[0] and not wraps[0]:
        if symmetry.count_horizontal is not None:
            sentences.append(
                "Left and right edges won't wrap: copies are limited to "
                f"{symmetry.count_horizontal} across."
            )
        else:
            sentences.append(
                f"Left and right edges won't wrap: {px} px across doesn't divide "
                f"the {size.w} px width."
            )
    if axes[1] and not wraps[1]:
        if symmetry.count_vertical is not None:
            sentences.append(
                "Top and bottom edges won't wrap: copies are limited to "
                f"{symmetry.count_vertical} down."
            )
        elif size.h % py:
            sentences.append(
                f"Top and bottom edges won't wrap: {py} px down doesn't divide "
                f"the {size.h} px height."
            )
        else:
            sentences.append(
                f"Top and bottom edges won't wrap: the {symmetry.shift} px shift "
                "doesn't line the rows up."
            )
    return " ".join(sentences)


class TilingDialog(QDialog):
    """Edit the intervals, shift and anchor of `symmetry`, for a `size` image painted
    with a dab of half-side `reach` (None when the active tool paints
    nothing). `limit` names the copy limit the active tool answers to, one of
    `LIMIT_DAB`, `LIMIT_FILL` or `NO_LIMIT`.

    `no_overpaint` says No Overpainting is ticked, so the copies line says
    painting makes none. It is a flag beside the real mode, not a tiling-free
    `symmetry`, since OK hands back `symmetry` with the fields applied and the
    mode must survive it."""

    def __init__(
        self,
        symmetry: Symmetry,
        size: Size,
        reach: int | None,
        parent=None,
        *,
        limit: str = LIMIT_DAB,
        no_overpaint: bool = False,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Tiling Settings")
        self._symmetry = symmetry
        self._size = size
        self._reach = reach
        self._limit = limit
        self._no_overpaint = no_overpaint

        self._across = self._interval_box(
            symmetry.interval_horizontal,
            "Image width",
            "How far apart copies repeat left to right, in pixels.",
        )
        self._down = self._interval_box(
            symmetry.interval_vertical,
            "Image height",
            "How far apart copies repeat top to bottom, in pixels.",
        )
        self._shift = QSpinBox(self)
        self._shift.setRange(0, MAX_TILING_FIELD)
        self._shift.setValue(symmetry.shift)
        self._shift.setSuffix(" px")
        self._shift.setToolTip(
            "How far each row of copies slides right of the one above, as in "
            "a brick wall. Needs Tiling set to Both, and both or neither "
            "axis limited by Copies."
        )
        self._count_across = self._count_box(
            symmetry.count_horizontal,
            "How many copies a stroke makes left to right, counting itself. "
            "Unlimited fills the image.",
        )
        self._count_down = self._count_box(
            symmetry.count_vertical,
            "How many copies a stroke makes top to bottom, counting itself. "
            "Unlimited fills the image.",
        )

        anchor_x, anchor_y = symmetry.anchor.at(size)
        self._opened_anchor = (anchor_x, anchor_y)
        self._anchor_x = self._anchor_box(anchor_x, size.w)
        self._anchor_y = self._anchor_box(anchor_y, size.h)

        self._copies = QLabel(self)
        self._copies.setWordWrap(True)

        form = QFormLayout()
        form.addRow("Interval &across", self._across)
        form.addRow("Interval &down", self._down)
        form.addRow("&Shift", self._shift)
        form.addRow("Co&pies across", self._count_across)
        form.addRow("Copi&es down", self._count_down)
        form.addRow("Anchor &x", self._anchor_x)
        form.addRow("Anchor &y", self._anchor_y)
        form.addRow(self._copies)

        buttons = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel, parent=self
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(buttons)

        boxes = (
            self._across,
            self._down,
            self._shift,
            self._count_across,
            self._count_down,
            self._anchor_x,
            self._anchor_y,
        )
        for box in boxes:
            box.valueChanged.connect(self._refresh_copies)
        self._refresh_copies()

    def _interval_box(self, value: int | None, special: str, tip: str) -> QSpinBox:
        box = QSpinBox(self)
        box.setRange(0, MAX_TILING_FIELD)
        box.setSpecialValueText(special)
        box.setValue(value or 0)
        box.setSuffix(" px")
        box.setToolTip(tip)
        return box

    def _count_box(self, value: int | None, tip: str) -> QSpinBox:
        box = QSpinBox(self)
        box.setRange(0, MAX_TILING_FIELD)
        box.setSpecialValueText("Unlimited")
        box.setValue(value or 0)
        box.setToolTip(tip)
        return box

    def _anchor_box(self, value: int, extent: int) -> QSpinBox:
        # The full extent rather than one period, so the number typed is the art's own coordinate.
        box = QSpinBox(self)
        box.setRange(0, max(0, extent - 1))
        box.setValue(value)
        box.setSuffix(" px")
        box.setEnabled(not self._size.is_empty)
        box.setToolTip(
            "Where the pattern's repeat starts, so the tiling lines and the "
            "dither line up with art already in the image. Applies on an axis "
            "only while it tiles."
        )
        return box

    def result_symmetry(self) -> Symmetry:
        """The symmetry handed in with this dialog's seven fields applied.

        A typed anchor belongs to the size the dialog was opened at. One left
        as it opened keeps the anchor handed in, so OK after a crop does not
        wipe an anchor placed at the old size that undoing the crop restores.
        """
        anchor_xy = (self._anchor_x.value(), self._anchor_y.value())
        anchor = self._symmetry.anchor
        if anchor_xy != self._opened_anchor:
            anchor = LatticeAnchor.placed(*anchor_xy, self._size)
        return replace(
            self._symmetry,
            interval_horizontal=self._across.value() or None,
            interval_vertical=self._down.value() or None,
            shift=self._shift.value(),
            anchor=anchor,
            count_horizontal=self._count_across.value() or None,
            count_vertical=self._count_down.value() or None,
        )

    def copies_text(self) -> str:
        return self._copies.text()

    def _refresh_copies(self) -> None:
        symmetry = self.result_symmetry()
        if not symmetry.tiling:
            text = (
                "Tiling is off: set View > Tiling to Horizontal, Vertical or Both."
            )
        elif self._no_overpaint:
            text = NO_OVERPAINT_TEXT
        elif self._size.is_empty:
            text = "Open an image to see how many copies a dab makes."
        elif self._reach is None:
            text = "Pick a painting tool to see how many copies a dab makes."
        elif self._limit == NO_LIMIT:
            text = "This tool repeats with no copy limit."
        elif self._limit == LIMIT_FILL:
            count = symmetry.copy_bound(self._size, 0)
            text = f"Up to {count} copies a fill, limit {MAX_FILL_SEEDS}."
            if count > MAX_FILL_SEEDS:
                # Only a contiguous fill has copies: a global one makes none.
                text += (
                    " Over the limit, a fill paints nothing, but a global fill "
                    "(Match on Global, or a Shift+click) makes no copies and "
                    "still works."
                )
        else:
            count = symmetry.copy_bound(self._size, self._reach)
            text = (
                f"Up to {count} copies a dab at this brush size, "
                f"limit {MAX_SYMMETRY_COPIES}."
            )
            if count > MAX_SYMMETRY_COPIES:
                text += " Over the limit, a stroke paints nothing."
        # No edge note under No Overpainting: nothing wraps, so it would be moot.
        if symmetry.tiling and not self._size.is_empty and not self._no_overpaint:
            note = edge_wrap_note(symmetry, self._size, (True, True))
            if note:
                text += " " + note
        self._copies.setText(text)
        # A copies line that gains a line while open is otherwise clipped.
        grow_to_fit(self)


__all__ = [
    "LIMIT_DAB",
    "LIMIT_FILL",
    "MAX_TILING_FIELD",
    "NO_LIMIT",
    "NO_OVERPAINT_TEXT",
    "TilingDialog",
    "edge_wrap_note",
    "edge_wraps",
]
