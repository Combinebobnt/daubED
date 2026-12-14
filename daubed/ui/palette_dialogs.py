"""Load Palette, Recolour Entries and Convert to Indexed: the palette dialogs
behind the `Image` menu.

**The first dialogs in the program that follow `operation_dialog.OperationDialog`'s
modal, collect-then-apply-on-accept shape rather than establishing it fresh.**
Values are read off the widgets only after `exec_()` returns `QDialog.Accepted`;
a cancelled dialog's edits are discarded by the caller instead of being read at
all, the same contract `OperationDialog.values()` and `GeometryDialog` already
carry.

Load Palette and Convert to Indexed reopen on their last accepted answer
(`remembered=`). A file palette is remembered as the blocks that were read,
never read again; a remembered source the image can no longer take falls
back to the default with the other fields kept.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, replace

import numpy as np
from PyQt5.QtCore import QRect, Qt
from PyQt5.QtGui import QColor, QPainter, QPen
from PyQt5.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from daubed.core import convert, palette_ops, palette_remap
from daubed.core.document import Document, depth_for
from daubed.core.layer import PixelKind
from daubed.core.palette import Palette
from daubed.io import palette_io
from daubed.io.doom_codec import DEFAULT_TRANSPARENT_INDEX
from daubed.io.palette_io import PaletteSet
from daubed.ops import aim
from daubed.ui.aim_row import AimRow
from daubed.ui.new_image_dialog import NO_OPEN_INDEXED, _entry_label
from daubed.ui.option_fields import OptionSliderField, align_unit_labels
from daubed.ui.palette_panel import (
    MIN_SWATCH,
    MIN_VISIBLE_ROWS,
    TRANSPARENT_MARK,
    PaletteScrollArea,
    PaletteStrip,
)


def consequences_for(
    document: Document,
    palette: Palette,
    *,
    mode: str = "attach",
    floating_max_index: int | None = None,
) -> tuple[list[str], str | None]:
    """What loading `palette` onto `document` would mean, computed once and
    shared between the dialog's live refresh and the window's own refusal
    check, which a load with no dialog still has to pass.

    Returns `(lines, refusal)`. In `"attach"` mode `refusal` is set instead of
    `lines` when the palette is too short for an index the document already
    uses: `Document.validate()` has no guard for this, so the check has to
    live here, before the attach happens. `"remap"` mode refuses only what
    `palette_remap` itself refuses, since moving onto a shorter palette is
    the point of remapping.

    `floating_max_index` is the highest index a floating Move piece holds.
    The lift erased those pixels from the layer, so the document alone cannot
    report them, and an attach under the piece would let it land out of range.
    Whenever the piece itself is past the palette's end the refusal names it
    beside the image, since the image alone may fit.
    """
    if mode == "remap":
        return _remap_consequences(document, palette)
    if mode != "attach":
        raise ValueError(f"unknown palette load mode {mode!r}")
    max_index = max(document.max_index_in_use(), floating_max_index or 0)
    if len(palette) <= max_index:
        piece_exceeds = floating_max_index is not None and floating_max_index >= len(palette)
        subject = "the image or the piece being moved" if piece_exceeds else "the image"
        return [], (
            f"This palette has {len(palette)} colours but {subject} uses "
            f"index {max_index}. Loading it would make those pixels vanish."
        )

    lines: list[str] = []
    promotion = promotion_for(document, palette)
    if promotion is not None:
        lines.append(promotion)
    current_transparent = (
        document.palette.transparent_index if document.palette is not None else None
    )
    if current_transparent is not None and palette.transparent_index is None:
        lines.append(
            f"This palette has no transparent entry. Index {current_transparent} "
            "is currently transparent and will become opaque colour."
        )
    return lines, None


def promotion_for(document: Document, palette: Palette) -> str | None:
    """The sentence saying attaching `palette` raises the save bit depth, or
    None when it does not. Read before the attach: it names the current depth.
    Shared with the window, which says it again for a load with no dialog."""
    needed = depth_for(document.max_index_in_use(), len(palette))
    if needed <= document.save_bit_depth:
        return None
    return (
        f"{len(palette)} colours. This image is saved at "
        f"{document.save_bit_depth} bits per pixel and will be promoted "
        f"to {needed}, because a {len(palette)}-entry palette cannot be "
        f"{document.save_bit_depth}-bit."
    )


def _remap_consequences(document: Document, palette: Palette) -> tuple[list[str], str | None]:
    """The remap half of `consequences_for`, read from the undithered LUT:
    dither moves pixels between neighbours but never decides a refusal."""
    source = document.palette
    if source is None:
        return [], "Only an indexed image has a palette to remap."
    try:
        result = palette_remap.precheck(document, palette)
    except palette_remap.RemapRefused as refusal:
        return [], str(refusal)
    if result is None:
        return ["The image is already in that palette, so nothing will change."], None
    carriers = palette_remap.carrier_indices(document)
    lut = palette_remap.index_luts(source, palette, carriers)[0, 0]

    lines: list[str] = []
    used = [np.unique(layer.pixels) for layer in document.layers if layer.pixels.size]
    in_use = np.unique(np.concatenate(used)) if used else np.zeros(1, dtype=np.intp)
    needed = depth_for(int(lut[in_use].max()), len(result))
    if needed > document.save_bit_depth:
        lines.append(
            f"{len(result)} colours. This image is saved at "
            f"{document.save_bit_depth} bits per pixel and will be promoted to {needed}."
        )

    lost = [i for i in carriers if palette.entries[i, 3] != 0]
    if len(lost) == 1:
        lines.append(
            f"Index {lost[0]} stays transparent, so the new palette's own colour "
            "there goes unused."
        )
    elif lost:
        named = ", ".join(str(i) for i in lost[:-1]) + f" and {lost[-1]}"
        lines.append(
            f"Indices {named} stay transparent, so the new palette's own colours "
            "there go unused."
        )

    counts = palette_ops.index_counts(document)
    alphas = source.entries[: len(counts), 3]
    if ((counts > 0) & (alphas != 0) & (alphas != 255)).any():
        lines.append(
            "Partly transparent pixels will become fully opaque: remapping "
            "matches colour only."
        )

    # Colour, not number: a renumbering that keeps the colour changes nothing
    # the user can see. Carriers are holes before and after.
    carriers_used = np.zeros(len(counts), dtype=bool)
    carriers_used[[i for i in carriers if i < len(counts)]] = True
    moved = (result.entries[lut[: len(counts)], :3] != source.entries[:, :3]).any(axis=1)
    changed = int(counts[moved & ~carriers_used].sum())
    lines.append(f"{changed:,} pixels change colour.")
    return lines, None


#: The Dither combo's rows: label, `palette_remap.METHODS` key, item tooltip.
DITHER_METHODS = (
    ("None", "none", "Every pixel moves to its nearest colour, with no mixing."),
    (
        "Ordered",
        "ordered",
        "A regular Bayer pattern between neighbouring colours. Fast, and it "
        "leaves a visible crosshatch.",
    ),
    (
        "Floyd-Steinberg",
        "floyd-steinberg",
        "Spreads each pixel's colour error onto its neighbours, for an organic "
        "mix. Slower on large images.",
    ),
    (
        "Atkinson",
        "atkinson",
        "Error diffusion that passes on only three quarters of the error, "
        "keeping more contrast on a small palette.",
    ),
)
assert tuple(key for _label, key, _tip in DITHER_METHODS) == palette_remap.METHODS


@dataclass(frozen=True)
class LoadPaletteAnswer:
    """What Load Palette was accepted with. `block` applies again only to
    the same `path`."""

    mode: str
    method: str
    amount: int
    path: str
    block: int


@dataclass(frozen=True)
class ConvertAnswer:
    """What Convert to Indexed was accepted with. `source` is `"own"`,
    `"file"` or `"open"`; `file_set` is the file palette held, if any."""

    source: str
    file_set: PaletteSet | None
    block: int
    open_uid: int | None
    nearest: bool
    method: str
    amount: int


def _select_method(combo: QComboBox, key: str) -> None:
    index = combo.findData(key)
    combo.setCurrentIndex(index if index >= 0 else 0)


class LoadPaletteDialog(QDialog):
    """A block picker, an Attach/Remap choice and a consequence line.
    `load_palette` always shows it, even for one block with no consequences,
    so the choice of what loading means is never skipped; `load_palette_path`
    never does."""

    def __init__(
        self,
        palette_set: PaletteSet,
        document: Document,
        parent=None,
        *,
        initial_block: int = 0,
        floating_max_index: int | None = None,
        remembered: LoadPaletteAnswer | None = None,
    ) -> None:
        # `remembered`: mode, method and amount to open on; the caller passes
        # its block through `initial_block` when the file is the same one.
        super().__init__(parent)
        self.setWindowTitle("Load Palette")
        self._palette_set = palette_set
        self._document = document
        # Fixed for the dialog's life: it is modal, so no piece moves under it.
        self._floating_max_index = floating_max_index
        self._block_index = max(0, min(initial_block, len(palette_set.palettes) - 1))
        self._consequences: dict[tuple[int, str], tuple[list[str], str | None]] = {}

        self._combo = QComboBox()
        self._combo.addItems(list(palette_set.block_labels))
        self._combo.setCurrentIndex(self._block_index)
        self._combo.currentIndexChanged.connect(self._on_block_changed)

        self._attach_radio = QRadioButton("Attach (keep indices)")
        self._attach_radio.setToolTip(
            "Keep every pixel's index and change only what colour each index means."
        )
        self._remap_radio = QRadioButton("Remap (nearest colour)")
        self._remap_radio.setToolTip(
            "Move every pixel to the nearest colour in the new palette. "
            "Transparent pixels stay transparent."
        )
        self._attach_radio.setChecked(True)
        mode_group = QButtonGroup(self)
        mode_group.addButton(self._attach_radio)
        mode_group.addButton(self._remap_radio)
        self._remap_radio.toggled.connect(self._refresh)

        self._method = QComboBox()
        for label, key, tip in DITHER_METHODS:
            self._method.addItem(label, key)
            self._method.setItemData(self._method.count() - 1, tip, Qt.ToolTipRole)
        self._method.setToolTip("How the remap mixes neighbouring colours. Remap only.")
        self._method.currentIndexChanged.connect(self._refresh)

        self._dither = OptionSliderField(0, 100, unit="%")
        self._dither.setValue(100)
        self._dither.setToolTip(
            "How strongly the chosen dither mixes neighbouring colours of the "
            "new palette. Remap only."
        )
        # Both greyed under Attach by `_refresh`, the amount under None too, and
        # nothing switches the mode from here: a disabled control cannot be
        # turned, so there is no knob to follow.

        self._preview = PaletteStrip()

        # A scroll area, not the strip added directly, for exactly the reason
        # `PalettePanel.strip_scroll` needs one: a full 16-row PLAYPAL block
        # drawn at its natural size does not compress when the dialog is
        # resized smaller than that, and forcing it to (an earlier version of
        # this dialog used a fixed size) makes the layout overlap the
        # consequence text below it instead of scrolling.
        self._preview_scroll = PaletteScrollArea()
        self._preview_scroll.setWidgetResizable(True)
        self._preview_scroll.setWidget(self._preview)
        self._preview_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self._preview_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self._preview_scroll.setMinimumHeight(MIN_VISIBLE_ROWS * MIN_SWATCH)

        self._consequence = QLabel()
        self._consequence.setWordWrap(True)

        self._buttons = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel | QDialogButtonBox.RestoreDefaults
        )
        self._buttons.accepted.connect(self.accept)
        self._buttons.rejected.connect(self.reject)
        self._buttons.button(QDialogButtonBox.RestoreDefaults).clicked.connect(
            self.restore_defaults
        )
        if remembered is not None:
            (self._remap_radio if remembered.mode == "remap" else self._attach_radio).setChecked(
                True
            )
            _select_method(self._method, remembered.method)
            self._dither.setValue(remembered.amount)

        form = QFormLayout()
        form.addRow(QLabel(f"Source: {palette_set.source}"))
        form.addRow("Block:", self._combo)
        modes = QHBoxLayout()
        modes.addWidget(self._attach_radio)
        modes.addWidget(self._remap_radio)
        modes.addStretch(1)
        form.addRow("Mode:", modes)
        form.addRow("Dither:", self._method)
        form.addRow("Amount:", self._dither)

        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(self._preview_scroll, 1)
        layout.addWidget(self._consequence)
        layout.addWidget(self._buttons)
        # A comfortable default for a 256-entry block, not a floor: the
        # scroll area above absorbs anything smaller than this instead of
        # clipping or overlapping.
        self.resize(360, 480)

        self._refresh()

    def _on_block_changed(self, index: int) -> None:
        self._block_index = max(0, index)
        self._refresh()

    def _refresh(self, *_args) -> None:
        palette = self._palette_set.palettes[self._block_index]
        self._preview.set_palette(palette)
        mode = self.mode()
        self._method.setEnabled(mode == "remap")
        self._dither.setEnabled(mode == "remap" and self._method.currentData() != "none")
        # Cached per block and mode: flipping back and forth reuses the answer,
        # and nothing it reports depends on the dither amount.
        key = (self._block_index, mode)
        if key not in self._consequences:
            self._consequences[key] = consequences_for(
                self._document,
                palette,
                mode=mode,
                floating_max_index=self._floating_max_index,
            )
        lines, refusal = self._consequences[key]
        self._consequence.setText(refusal if refusal is not None else "\n".join(lines))
        self._buttons.button(QDialogButtonBox.Ok).setEnabled(refusal is None)

    def chosen_palette(self) -> Palette:
        """The block last selected. Meaningful only after `exec_()` returns
        `Accepted`."""
        return self._palette_set.palettes[self._block_index]

    def mode(self) -> str:
        """`"attach"` or `"remap"`. Meaningful only after `exec_()` returns
        `Accepted`."""
        return "remap" if self._remap_radio.isChecked() else "attach"

    def dither_method(self) -> str:
        """One of `palette_remap.METHODS`, `"none"` in Attach mode. Meaningful
        only after `exec_()` returns `Accepted`."""
        return self._method.currentData() if self.mode() == "remap" else "none"

    def dither_amount(self) -> int:
        """Dither strength in percent, 0 in Attach mode or with no dither.
        Meaningful only after `exec_()` returns `Accepted`."""
        return self._dither.value() if self.dither_method() != "none" else 0

    def restore_defaults(self) -> None:
        """Attach, the first method, 100%, block 0. Widgets only."""
        self._attach_radio.setChecked(True)
        self._method.setCurrentIndex(0)
        self._dither.setValue(100)
        self._combo.setCurrentIndex(0)

    def answer(self, path: str) -> LoadPaletteAnswer:
        """The fields as they stand, for a file read from `path`."""
        return LoadPaletteAnswer(
            mode=self.mode(),
            method=self._method.currentData(),
            amount=self._dither.value(),
            path=path,
            block=self._block_index,
        )


#: Said after an exact refusal that Nearest colour would get past.
TRY_NEAREST = "Choose Nearest colour to move them to their nearest entry instead."


def _plural(count: int, noun: str) -> str:
    return f"{count:,} {noun}" + ("" if count == 1 else "s")


class ConvertToIndexedDialog(QDialog):
    """Where the palette comes from, for a truecolour image that never had one,
    and how colours are matched to it.

    Three sources: the image's own colours (exact by construction, and the
    default when they fit), a palette file, or another open indexed image.
    Matching is Exact unless the user picks Nearest colour, with Load
    Palette's dither choices. The consequence line is a dry run of the real
    conversion (under Nearest, its search-free precheck) and OK is live only
    when it would succeed.

    The file and open-image pickers mirror New Image's rather than sharing
    one widget: that dialog has no document to convert, and this one needs
    the dry run against each choice.
    """

    def __init__(
        self,
        document: Document,
        document_set=None,
        parent=None,
        *,
        hole_index: int = DEFAULT_TRANSPARENT_INDEX,
        remembered: ConvertAnswer | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Convert to Indexed")
        self._document = document
        self._hole_index = hole_index
        self._file_set: PaletteSet | None = None
        self._file_palettes: tuple[Palette, ...] = ()
        # Keyed by `id` and match, holding the palette too so the id cannot be
        # reused. Nothing a dry run says depends on the dither.
        self._dry_runs: dict[
            tuple[int, convert.MatchStrategy], tuple[Palette, str, bool, Palette | None]
        ] = {}

        try:
            self._own_palette: Palette | None = convert.palette_from_colours(document)
            own_label = f"This image's own colours ({len(self._own_palette)})"
            own_tip = "Exactly the colours the image uses, so nothing changes."
        except convert.PaletteTooLarge as too_many:
            self._own_palette = None
            own_label = f"This image's own colours ({too_many.count:,}, too many)"
            own_tip = str(too_many)
        self._own_radio = QRadioButton(own_label)
        self._own_radio.setToolTip(own_tip)
        self._own_radio.setEnabled(self._own_palette is not None)

        self._from_file_radio = QRadioButton("From a file:")
        self._browse_button = QPushButton("Browse...")
        self._file_label = QLabel("(none chosen)")
        self._block_combo = QComboBox()
        self._block_combo.setEnabled(False)

        self._from_open_radio = QRadioButton("From an open indexed image:")
        self._open_combo = QComboBox()
        self._open_documents = tuple(
            entry
            for entry in (document_set if document_set is not None else ())
            if entry.document.kind is PixelKind.INDEX8
            and entry.document.palette is not None
        )
        for entry in self._open_documents:
            self._open_combo.addItem(_entry_label(entry, document_set))
        if not self._open_documents:
            # Disabled and labelled rather than hidden, as in New Image.
            self._from_open_radio.setEnabled(False)
            self._from_open_radio.setToolTip(NO_OPEN_INDEXED)
            self._open_combo.setEnabled(False)
            self._open_combo.addItem(NO_OPEN_INDEXED)

        self._default_source().setChecked(True)
        source_group = QButtonGroup(self)
        for button in (self._own_radio, self._from_file_radio, self._from_open_radio):
            source_group.addButton(button)

        self._exact_radio = QRadioButton("Exact")
        self._exact_radio.setToolTip(
            "Only colours already in the palette convert. Anything else refuses "
            "with a count, so nothing changes on screen."
        )
        self._nearest_radio = QRadioButton("Nearest colour")
        self._nearest_radio.setToolTip(
            "A colour with no exact entry moves to the nearest fully opaque one. "
            "Transparent pixels stay transparent, and partly transparent ones "
            "must match exactly."
        )
        self._exact_radio.setChecked(True)
        match_group = QButtonGroup(self)
        match_group.addButton(self._exact_radio)
        match_group.addButton(self._nearest_radio)

        # Built exactly as Load Palette builds its own.
        self._method = QComboBox()
        for label, key, tip in DITHER_METHODS:
            self._method.addItem(label, key)
            self._method.setItemData(self._method.count() - 1, tip, Qt.ToolTipRole)
        self._method.setToolTip(
            "How Nearest colour mixes neighbouring colours. Nearest colour only."
        )
        self._dither = OptionSliderField(0, 100, unit="%")
        self._dither.setValue(100)
        self._dither.setToolTip(
            "How strongly the chosen dither mixes neighbouring colours of the "
            "palette. Nearest colour only."
        )

        self._preview = PaletteStrip()
        # A scroll area with the same floor `LoadPaletteDialog` uses, for the
        # reason recorded there.
        self._preview_scroll = PaletteScrollArea()
        self._preview_scroll.setWidgetResizable(True)
        self._preview_scroll.setWidget(self._preview)
        self._preview_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self._preview_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self._preview_scroll.setMinimumHeight(MIN_VISIBLE_ROWS * MIN_SWATCH)

        self._consequence = QLabel()
        self._consequence.setWordWrap(True)

        self._buttons = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel | QDialogButtonBox.RestoreDefaults
        )
        self._buttons.accepted.connect(self.accept)
        self._buttons.rejected.connect(self.reject)
        self._buttons.button(QDialogButtonBox.RestoreDefaults).clicked.connect(
            self.restore_defaults
        )

        file_row = QHBoxLayout()
        file_row.addWidget(self._from_file_radio)
        file_row.addWidget(self._browse_button)
        file_row.addWidget(self._file_label, 1)
        block_row = QHBoxLayout()
        block_row.addWidget(QLabel("Block:"))
        block_row.addWidget(self._block_combo, 1)
        open_row = QHBoxLayout()
        open_row.addWidget(self._from_open_radio)
        open_row.addWidget(self._open_combo, 1)

        source_layout = QVBoxLayout()
        source_layout.addWidget(self._own_radio)
        source_layout.addLayout(file_row)
        source_layout.addLayout(block_row)
        source_layout.addLayout(open_row)
        source_box = QGroupBox("Palette")
        source_box.setLayout(source_layout)

        matches = QHBoxLayout()
        matches.addWidget(self._exact_radio)
        matches.addWidget(self._nearest_radio)
        matches.addStretch(1)
        match_form = QFormLayout()
        match_form.addRow("Match:", matches)
        match_form.addRow("Dither:", self._method)
        match_form.addRow("Amount:", self._dither)

        layout = QVBoxLayout(self)
        layout.addWidget(source_box)
        layout.addLayout(match_form)
        layout.addWidget(self._preview_scroll, 1)
        layout.addWidget(self._consequence)
        layout.addWidget(self._buttons)
        self.resize(420, 600)

        # Before the refresh wiring: each restored field would run a dry run.
        if remembered is not None:
            self._restore(remembered)
        self._browse_button.clicked.connect(self._browse_for_palette)
        self._block_combo.currentIndexChanged.connect(self._refresh)
        self._open_combo.currentIndexChanged.connect(self._refresh)
        for button in (self._own_radio, self._from_file_radio, self._from_open_radio):
            button.toggled.connect(self._refresh)
        self._nearest_radio.toggled.connect(self._refresh)
        self._method.currentIndexChanged.connect(self._refresh)
        self._refresh()

    def _default_source(self) -> QRadioButton:
        return self._own_radio if self._own_palette is not None else self._from_file_radio

    def _restore(self, answer: ConvertAnswer) -> None:
        if answer.file_set is not None:
            self._hold_file(answer.file_set, answer.block)
        source = self._default_source()
        if answer.source == "file" and answer.file_set is not None:
            source = self._from_file_radio
        elif answer.source == "open":
            uids = [entry.uid for entry in self._open_documents]
            if answer.open_uid in uids:
                self._open_combo.setCurrentIndex(uids.index(answer.open_uid))
                source = self._from_open_radio
        source.setChecked(True)
        (self._nearest_radio if answer.nearest else self._exact_radio).setChecked(True)
        _select_method(self._method, answer.method)
        self._dither.setValue(answer.amount)

    def restore_defaults(self) -> None:
        """The state the dialog opens on with no memory, no file held.
        Widgets only."""
        self._file_set = None
        self._file_palettes = ()
        self._file_label.setText("(none chosen)")
        self._block_combo.blockSignals(True)
        self._block_combo.clear()
        self._block_combo.setEnabled(False)
        self._block_combo.blockSignals(False)
        if self._open_documents:
            self._open_combo.setCurrentIndex(0)
        self._default_source().setChecked(True)
        self._exact_radio.setChecked(True)
        self._method.setCurrentIndex(0)
        self._dither.setValue(100)
        self._refresh()

    def answer(self) -> ConvertAnswer:
        """The fields as they stand, for the caller to remember on OK."""
        if self._own_radio.isChecked():
            source = "own"
        elif self._from_open_radio.isChecked():
            source = "open"
        else:
            source = "file"
        index = self._open_combo.currentIndex()
        open_uid = (
            self._open_documents[index].uid
            if 0 <= index < len(self._open_documents) else None
        )
        return ConvertAnswer(
            source=source,
            file_set=self._file_set,
            block=max(0, self._block_combo.currentIndex()),
            open_uid=open_uid,
            nearest=self._nearest_radio.isChecked(),
            method=self._method.currentData(),
            amount=self._dither.value(),
        )

    def _hold_file(self, palette_set: PaletteSet, block: int = 0) -> None:
        """Hold `palette_set`'s blocks as the file source, `block` chosen."""
        self._file_set = palette_set
        self._file_palettes = palette_set.palettes
        self._file_label.setText(palette_set.source)
        self._block_combo.blockSignals(True)
        self._block_combo.clear()
        self._block_combo.addItems(list(palette_set.block_labels))
        self._block_combo.setCurrentIndex(max(0, min(block, len(palette_set.palettes) - 1)))
        self._block_combo.setEnabled(len(palette_set.palettes) > 1)
        self._block_combo.blockSignals(False)

    def _browse_for_palette(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Palette to convert into", os.getcwd(),
            palette_io.palette_filter_string(),
        )
        if not path:
            return
        try:
            palette_set = palette_io.read_palettes(path)
        except (palette_io.PaletteReadError, OSError) as exc:
            QMessageBox.critical(
                self, "Could not read palette", f"{os.path.basename(path)}\n\n{exc}"
            )
            return
        self._hold_file(palette_set)
        self._from_file_radio.setChecked(True)
        self._refresh()

    def _dry_run(
        self, palette: Palette, match: convert.MatchStrategy
    ) -> tuple[str, bool, Palette | None]:
        """The consequence line, whether OK is live, and the palette the
        conversion would leave (None on a refusal). Exact runs a real
        conversion that is thrown away; Nearest runs `closest_precheck`,
        which counts without searching. Cached per palette and match."""
        key = (id(palette), match)
        cached = self._dry_runs.get(key)
        if cached is not None and cached[0] is palette:
            return cached[1], cached[2], cached[3]
        if match is convert.MatchStrategy.CLOSEST:
            text, ok, result = self._nearest_dry_run(palette)
        else:
            text, ok, result = self._exact_dry_run(palette)
        self._dry_runs[key] = (palette, text, ok, result)
        return text, ok, result

    def _exact_dry_run(self, palette: Palette) -> tuple[str, bool, Palette | None]:
        try:
            conversion = convert.to_indexed(self._document, palette)
        except convert.ConversionRefused as refused:
            text = str(refused)
            # Nearest colour gets past opaque and clear misses, never a partly
            # transparent one or a layer's blend, so it is offered only then.
            if (
                not isinstance(refused, convert.LayerBlendRefused)
                and not self.uses_own_colours()
                and not any(0 < colour[3] < 255 for colour in refused.colors)
            ):
                text += " " + TRY_NEAREST
            return text, False, None
        # Counted from the result: a palette with no transparent entry
        # gains one for the image's fully transparent pixels.
        result = conversion.scalars.palette
        text = f"{len(result)} colours. Converts exactly."
        if len(result) > len(palette):
            text = (
                f"{len(result)} colours, with a transparent entry added "
                f"at {len(palette)}. Converts exactly."
            )
        return text, True, result

    def _nearest_dry_run(self, palette: Palette) -> tuple[str, bool, Palette | None]:
        try:
            plan = convert.closest_precheck(self._document, palette, self._hole_index)
        except convert.ConversionRefused as refused:
            return str(refused), False, None
        result = plan.palette
        sentences = [f"{len(result)} colours."]
        if plan.appended_at is not None:
            sentences = [
                f"{len(result)} colours, with a transparent entry added at "
                f"{plan.appended_at}."
            ]
        if plan.changed_pixels:
            sentences.append(
                f"{_plural(plan.changed_pixels, 'pixel')} "
                f"({_plural(plan.changed_colours, 'colour')}) "
                f"{'moves to its' if plan.changed_pixels == 1 else 'move to their'} "
                "nearest entry."
            )
        else:
            sentences.append("Converts exactly.")
        if plan.hole_index is not None:
            sentences.append(
                f"Index {plan.hole_index} becomes transparent for the image's "
                "clear pixels, so its colour goes unused."
            )
        return " ".join(sentences), True, result

    def _refresh(self, *_args) -> None:
        own = self.uses_own_colours()
        # The image's own colours are exact by construction, so the whole
        # match row greys rather than offering a choice that changes nothing.
        self._exact_radio.setEnabled(not own)
        self._nearest_radio.setEnabled(not own)
        nearest = self.match() is convert.MatchStrategy.CLOSEST
        self._method.setEnabled(nearest)
        self._dither.setEnabled(nearest and self._method.currentData() != "none")

        palette = self.chosen_palette()
        result = None
        if palette is None:
            text, ok = "Choose a palette file to convert into.", False
        else:
            text, ok, result = self._dry_run(palette, self.match())
        # The palette the image would carry, so an appended transparent entry
        # or a hole shows; `chosen_palette` stays as chosen, since the core
        # makes both.
        self._preview.set_palette(result if result is not None else palette)
        self._consequence.setText(text)
        self._buttons.button(QDialogButtonBox.Ok).setEnabled(ok)

    def match(self) -> convert.MatchStrategy:
        """`EXACT` or `CLOSEST`, always `EXACT` from the image's own colours.
        Meaningful only after `exec_()` returns `Accepted`."""
        if self._nearest_radio.isChecked() and not self.uses_own_colours():
            return convert.MatchStrategy.CLOSEST
        return convert.MatchStrategy.EXACT

    def dither_method(self) -> str:
        """One of `palette_remap.METHODS`, `"none"` under Exact. Meaningful
        only after `exec_()` returns `Accepted`."""
        if self.match() is convert.MatchStrategy.CLOSEST:
            return self._method.currentData()
        return "none"

    def dither_amount(self) -> int:
        """Dither strength in percent, 0 under Exact or with no dither.
        Meaningful only after `exec_()` returns `Accepted`."""
        return self._dither.value() if self.dither_method() != "none" else 0

    def uses_own_colours(self) -> bool:
        """Whether the image's own colours are the chosen source. The window
        then rebuilds that palette after landing a live tool, since a pending
        shape's colour is not in the one this dialog previewed."""
        return self._own_radio.isChecked()

    def chosen_palette(self) -> Palette | None:
        """The palette the chosen source gives, or None if it gives none yet.
        Meaningful only after `exec_()` returns `Accepted`."""
        if self._own_radio.isChecked():
            return self._own_palette
        if self._from_open_radio.isChecked():
            index = self._open_combo.currentIndex()
            if 0 <= index < len(self._open_documents):
                return self._open_documents[index].document.palette
            return None
        if not self._file_palettes:
            return None
        block = max(0, min(self._block_combo.currentIndex(), len(self._file_palettes) - 1))
        return self._file_palettes[block]


class _SwatchRow(QWidget):
    """A read-only row of colour swatches: the before/after strip inside
    Recolour Entries. No interaction, unlike `PaletteStrip`: nothing here is
    ever the thing a click should change."""

    _SWATCH = 20

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._colours: tuple[tuple[int, int, int, int], ...] = ()
        self.setFixedHeight(self._SWATCH)
        self.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)

    def set_colours(self, colours) -> None:
        self._colours = tuple(colours)
        self.setFixedWidth(max(1, len(self._colours) * self._SWATCH))
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        for i, (red, green, blue, alpha) in enumerate(self._colours):
            rect = QRect(i * self._SWATCH, 0, self._SWATCH, self._SWATCH)
            painter.fillRect(rect, QColor(red, green, blue))
            if alpha == 0:
                painter.setPen(QPen(TRANSPARENT_MARK, 1))
                painter.drawLine(rect.topLeft(), rect.bottomRight())
                painter.drawLine(rect.topRight(), rect.bottomLeft())
        painter.end()


RAMP_NEEDS_TWO = "Mark at least two entries to ramp between."
NOTHING_TO_AIM = "These entries are all transparent, so there is nothing to measure."
SWITCHED_TO_SHIFT = "Switched to Shift by."
AIM_TIP = (
    "Move Shift by's sliders so the ticked figures land on their targets, as one "
    "edit. You can still adjust them before OK."
)


class RecolourEntriesDialog(QDialog):
    """Recolour every marked entry: set them all to one colour, shift them by
    a hue, saturation and lightness amount (Hue / Saturation's Perceptual
    method), colorize them to one absolute hue and saturation, tint them
    toward a chosen colour, or fill them with an even ramp between two colours
    (by rank in index order, each entry keeping its own alpha). Whichever
    mode, one `Palette.with_entries` call on accept, so this dialog costs the
    document exactly one history item however long the user spends adjusting
    spinboxes.

    **Two colour buttons, and they mean different things.** "Set all to"
    replaces each entry outright, alpha included; "Tint toward" is only a
    blend target and never touches alpha. The Colorize and Tint modes route
    through `colorized_entries`/`tinted_entries` rather than `set_entries`
    for that reason: a recolour that made a transparent index opaque would
    punch a hole in the image.

    `ask_for_colour` is `MainWindow._ask_for_colour`, passed in rather than
    imported: it opens daubED's own colour dialog parented on the main
    window, and passing the bound method is what lets a test patch one seam
    (`window._ask_for_colour`) instead of two.
    """

    def __init__(
        self,
        palette: Palette,
        marked_indices,
        index_counts: np.ndarray,
        ask_for_colour,
        parent=None,
        *,
        pick=None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Recolour Entries")
        self._palette = palette
        self._indices = tuple(sorted(marked_indices))
        self._index_counts = index_counts
        self._ask_for_colour = ask_for_colour
        first = self._indices[0] if self._indices else 0
        self._chosen_colour = tuple(int(v) for v in palette.entries[first])
        self._changes: dict[int, tuple[int, int, int, int]] = {}

        header = QLabel(self._header_text())

        self._set_all_radio = QRadioButton("Set all to")
        self._set_all_radio.setChecked(True)
        self._colour_button = QPushButton()
        self._colour_button.clicked.connect(self._pick_colour)

        self._shift_radio = QRadioButton("Shift by")
        self._hue = OptionSliderField(-180, 180, unit="° hue")
        self._saturation = OptionSliderField(-100, 100, unit="% saturation")
        self._lightness = OptionSliderField(-100, 100, unit="% lightness")

        self._colorize_radio = QRadioButton("Colorize to")
        self._colorize_hue = OptionSliderField(0, 359, unit="° hue")
        self._colorize_saturation = OptionSliderField(0, 100, unit="% saturation")

        self._tint_radio = QRadioButton("Tint toward")
        self._tint_colour = tuple(int(v) for v in palette.entries[first])
        self._tint_button = QPushButton()
        self._tint_button.clicked.connect(self._pick_tint_colour)
        self._tint_amount = OptionSliderField(0, 100, unit="% amount")
        align_unit_labels(
            field.unit_label
            for field in (
                self._hue,
                self._saturation,
                self._lightness,
                self._colorize_hue,
                self._colorize_saturation,
                self._tint_amount,
            )
        )

        # The run's own ends by default, so accepting straight away fills the
        # interior and leaves both ends as they were.
        last = self._indices[-1] if self._indices else 0
        self._ramp_radio = QRadioButton("Ramp from")
        self._ramp_from = tuple(int(v) for v in palette.entries[first])
        self._ramp_to = tuple(int(v) for v in palette.entries[last])
        self._ramp_from_button = QPushButton()
        self._ramp_from_button.clicked.connect(self._pick_ramp_from)
        self._ramp_to_button = QPushButton()
        self._ramp_to_button.clicked.connect(self._pick_ramp_to)
        self._ramp_swap_button = QPushButton("Swap")
        self._ramp_swap_button.clicked.connect(self._swap_ramp)
        self._style_ramp_buttons()
        self._style_colour_buttons()
        if len(self._indices) < 2:
            for widget in (
                self._ramp_radio,
                self._ramp_from_button,
                self._ramp_to_button,
                self._ramp_swap_button,
            ):
                widget.setEnabled(False)
                widget.setToolTip(RAMP_NEEDS_TWO)

        mode_group = QButtonGroup(self)
        mode_group.addButton(self._set_all_radio)
        mode_group.addButton(self._shift_radio)
        mode_group.addButton(self._colorize_radio)
        mode_group.addButton(self._tint_radio)
        mode_group.addButton(self._ramp_radio)

        for widget in (
            self._set_all_radio,
            self._colour_button,
            self._shift_radio,
            self._colorize_radio,
            self._tint_radio,
            self._ramp_radio,
        ):
            widget.clicked.connect(self._recompute)
        # Turning a Shift knob has to select Shift by first, the same way
        # `_pick_colour` selects Set all to: otherwise turning a knob while
        # Set all to is checked recomputes as Set all to and the knob visibly
        # does nothing, with no indication why.
        self._hue.valueChanged.connect(self._use_shift_mode)
        self._saturation.valueChanged.connect(self._use_shift_mode)
        self._lightness.valueChanged.connect(self._use_shift_mode)
        # The same trap, so the same wiring, for each new mode's own knobs.
        self._colorize_hue.valueChanged.connect(self._use_colorize_mode)
        self._colorize_saturation.valueChanged.connect(self._use_colorize_mode)
        self._tint_amount.valueChanged.connect(self._use_tint_mode)

        form = QFormLayout()
        form.addRow(self._set_all_radio, self._colour_button)
        form.addRow(self._shift_radio, self._hue)
        form.addRow("", self._saturation)
        form.addRow("", self._lightness)
        self._aim_region, aim_note = aim.entries_region(palette, self._indices, index_counts)
        self._aim_unused = bool(aim_note)
        self.aim_row = AimRow(
            self._aim_figures, self._aim_at, pick=pick, choose_colour=self._choose_aim_colour,
            region_name=self._aim_region_name, standing_note=aim_note, aim_tip=AIM_TIP,
        )
        form.addRow(self.aim_row)
        form.addRow(self._colorize_radio, self._colorize_hue)
        form.addRow("", self._colorize_saturation)
        form.addRow(self._tint_radio, self._tint_button)
        form.addRow("", self._tint_amount)
        ramp_row = QHBoxLayout()
        ramp_row.addWidget(self._ramp_from_button, 1)
        ramp_row.addWidget(QLabel("to"))
        ramp_row.addWidget(self._ramp_to_button, 1)
        ramp_row.addWidget(self._ramp_swap_button)
        form.addRow(self._ramp_radio, ramp_row)

        self._before_row = _SwatchRow()
        self._after_row = _SwatchRow()
        self._footnote = QLabel()
        self._footnote.setWordWrap(True)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.addWidget(header)
        layout.addLayout(form)
        layout.addWidget(QLabel("Before:"))
        layout.addWidget(self._before_row)
        layout.addWidget(QLabel("After:"))
        layout.addWidget(self._after_row)
        layout.addWidget(self._footnote)
        layout.addWidget(buttons)

        self._before_row.set_colours(
            tuple(int(v) for v in palette.entries[i]) for i in self._indices
        )
        self._recompute()

    def _header_text(self) -> str:
        n = len(self._indices)
        if n == 0:
            return "0 entries selected"
        lo, hi = self._indices[0], self._indices[-1]
        if self._indices == tuple(range(lo, hi + 1)) and n > 1:
            return f"{n} entries selected (indices {lo}-{hi})"
        return f"{n} entries selected"

    def _pick_colour(self) -> None:
        chosen = self._ask_for_colour(self._chosen_colour, "Recolour Entries")
        if chosen is None:
            return
        self._chosen_colour = chosen
        self._set_all_radio.setChecked(True)
        self._style_colour_buttons()
        self._recompute()

    def _pick_tint_colour(self) -> None:
        chosen = self._ask_for_colour(self._tint_colour, "Tint toward")
        if chosen is None:
            return
        self._tint_colour = chosen
        self._tint_radio.setChecked(True)
        self._style_colour_buttons()
        self._recompute()

    def _pick_ramp_from(self) -> None:
        chosen = self._ask_for_colour(self._ramp_from, "Ramp from")
        if chosen is None:
            return
        self._ramp_from = chosen
        self._use_ramp_mode()

    def _pick_ramp_to(self) -> None:
        chosen = self._ask_for_colour(self._ramp_to, "Ramp to")
        if chosen is None:
            return
        self._ramp_to = chosen
        self._use_ramp_mode()

    def _swap_ramp(self) -> None:
        self._ramp_from, self._ramp_to = self._ramp_to, self._ramp_from
        self._use_ramp_mode()

    def _use_ramp_mode(self) -> None:
        self._ramp_radio.setChecked(True)
        self._style_ramp_buttons()
        self._recompute()

    def _style_colour_buttons(self) -> None:
        # From the start, not only after a pick: an unpainted button shows blank.
        # Tint ignores alpha, so its button is opaque as the ramp's are.
        for button, colour in (
            (self._colour_button, self._chosen_colour),
            (self._tint_button, (*self._tint_colour[:3], 255)),
        ):
            button.setStyleSheet(
                f"background-color: rgba({colour[0]}, {colour[1]}, {colour[2]}, {colour[3]})"
            )

    def _style_ramp_buttons(self) -> None:
        # RGB only: the ramp keeps each entry's own alpha, so the buttons show none.
        # Left unstyled when greyed: a stylesheet fill would hide the disabled look.
        if len(self._indices) < 2:
            return
        for button, colour in (
            (self._ramp_from_button, self._ramp_from),
            (self._ramp_to_button, self._ramp_to),
        ):
            button.setStyleSheet(
                f"background-color: rgb({colour[0]}, {colour[1]}, {colour[2]})"
            )

    def _shift_values(self) -> dict:
        return {
            "hue": self._hue.value(),
            "saturation": self._saturation.value(),
            "lightness": self._lightness.value(),
        }

    def _aim_figures(self, kind):
        """The marked entries under Shift by's sliders, whichever mode shows."""
        if self._aim_region.is_empty:
            return NOTHING_TO_AIM
        return aim.entries_now(self._aim_region, self._shift_values(), kind)

    def _aim_at(self, target):
        """Set Shift by's three sliders so the marked entries land on
        `target`, select Shift by, and recompute once."""
        if self._aim_region.is_empty:
            return None
        changed, solution = aim.entries_aim(self._aim_region, self._shift_values(), target)
        if not self._shift_radio.isChecked():
            solution = replace(solution, notes=(*solution.notes, SWITCHED_TO_SHIFT))
        fields = {"hue": self._hue, "saturation": self._saturation, "lightness": self._lightness}
        for knob, value in changed.items():
            fields[knob].show_value(value)
        self._shift_radio.setChecked(True)
        self._recompute()
        return solution

    def _aim_region_name(self) -> str:
        """The marked entries `entries_region` measures: the ones in use,
        or every opaque one when none is."""
        count = len(self._aim_region.weights)
        in_use = "" if self._aim_unused else " in use"
        if count == 1:
            return f"the marked entry{in_use} (Shift by)"
        return f"the {count} marked entries{in_use} (Shift by)"

    def _choose_aim_colour(self):
        first = self._indices[0] if self._indices else 0
        return self._ask_for_colour(tuple(int(v) for v in self._palette.entries[first]), "Aim at")

    def _use_shift_mode(self, _value: int) -> None:
        self._shift_radio.setChecked(True)
        self._recompute()

    def _use_colorize_mode(self, _value: int) -> None:
        self._colorize_radio.setChecked(True)
        self._recompute()

    def _use_tint_mode(self, _value: int) -> None:
        self._tint_radio.setChecked(True)
        self._recompute()

    def _recompute(self) -> None:
        if self._set_all_radio.isChecked():
            self._changes = palette_ops.set_entries(
                self._palette.entries, self._indices, self._chosen_colour
            )
        elif self._colorize_radio.isChecked():
            self._changes = palette_ops.colorized_entries(
                self._palette.entries,
                self._indices,
                hue=self._colorize_hue.value(),
                saturation=self._colorize_saturation.value(),
            )
        elif self._ramp_radio.isChecked():
            self._changes = palette_ops.ramped_entries(
                self._palette.entries, self._indices, self._ramp_from, self._ramp_to
            )
        elif self._tint_radio.isChecked():
            self._changes = palette_ops.tinted_entries(
                self._palette.entries,
                self._indices,
                colour=self._tint_colour[:3],
                amount=self._tint_amount.value(),
            )
        else:
            self._changes = palette_ops.shifted_entries(
                self._palette.entries,
                self._indices,
                hue=self._hue.value(),
                saturation=self._saturation.value(),
                lightness=self._lightness.value(),
            )
        self._after_row.set_colours(self._changes[i] for i in self._indices)

        # Only entries whose colour moves: a hue shift leaves a grey as it was.
        changing = [
            i
            for i in self._indices
            if tuple(self._changes[i]) != tuple(int(v) for v in self._palette.entries[i])
        ]
        pixel_count = (
            int(sum(self._index_counts[i] for i in changing))
            if len(self._index_counts)
            else 0
        )
        self._footnote.setText(
            f"The indices are untouched. {pixel_count:,} pixels change colour."
        )
        if getattr(self, "aim_row", None) is not None:
            self.aim_row.refresh()

    def changes(self) -> dict[int, tuple[int, int, int, int]]:
        """The `{index: rgba}` change dict for the mode last selected.
        Meaningful only after `exec_()` returns `Accepted`."""
        return dict(self._changes)


__all__ = [
    "ConvertToIndexedDialog",
    "LoadPaletteDialog",
    "RecolourEntriesDialog",
    "consequences_for",
    "promotion_for",
]
