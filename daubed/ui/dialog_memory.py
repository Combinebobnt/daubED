"""What each dialog reopens on, and the session store for the ones that remember.

A dialog that applies settings reopens on the values last accepted with OK,
for the rest of the session. Cancel records nothing, and undo or redo never
touch a memory: undoing a resize and reopening Resize Image is exactly the
moment the user wants the numbers they just used. A refusal after OK keeps
them too, so the user can fix the one field that refused.

Memories are frozen dataclasses defined beside their dialogs, so the store
never copies. They last the session only; persisting one later is a backend
swap here, with diff-only keys through `Settings` as `packer_layout` does.

`POLICY` names every `QDialog` subclass under `daubed.ui` and says whether it
remembers, and where, or why it is exempt. It is written out by hand on
purpose: a table read from the code would only prove the code equals itself.
A new dialog turns `tests/test_dialog_memory.py` red until someone decides.
"""

from __future__ import annotations

from dataclasses import dataclass

RESIZE = "resize"
CANVAS_SIZE = "canvas_size"
OFFSET_IMAGE = "offset_image"
OFFSET_LAYER = "offset_layer"
CONVERT_TO_INDEXED = "convert_to_indexed"
LOAD_PALETTE = "load_palette"
COLOR_LOOKUP = "color_lookup"
ALPHA_FROM_LAYER = "alpha_from_layer"
SAVE_JPEG = "save_jpeg"
SAVE_AVIF = "save_avif"
SAVE_WEBP = "save_webp"

KEYS = (
    RESIZE, CANVAS_SIZE, OFFSET_IMAGE, OFFSET_LAYER, CONVERT_TO_INDEXED,
    LOAD_PALETTE, COLOR_LOOKUP, ALPHA_FROM_LAYER, SAVE_JPEG, SAVE_AVIF,
    SAVE_WEBP,
)


class DialogMemory:
    """The last accepted answer per dialog key, for this session."""

    def __init__(self):
        self._answers = {}

    def recall(self, key):
        if key not in KEYS:
            raise KeyError(key)
        return self._answers.get(key)

    def record(self, key, answer):
        if key not in KEYS:
            raise KeyError(key)
        self._answers[key] = answer


@dataclass(frozen=True)
class SaveQualityAnswer:
    """A lossy save prompt's answer: quality, and WebP's lossy flag."""

    quality: int
    lossless: bool = False


@dataclass(frozen=True)
class Remembers:
    where: str


@dataclass(frozen=True)
class Exempt:
    reason: str


@dataclass(frozen=True)
class _Pending:
    pass


Pending = _Pending()

_OPERATION = Remembers(
    "MainWindow._operation(name).options, stored on OK by "
    "_store_operation_values")
_SHOWS_DOCUMENT = Exempt(
    "shows the document's own current state, which undo restores")
_NOT_APPLYING = Exempt(
    "not a value-applying dialog, or owns persistent state already")

POLICY = {
    # Operation dialogs: the operation's stored options.
    "OperationDialog": _OPERATION,
    "EffectBrushSettingsWindow": Remembers(
        "MainWindow._operation(name).options, stored on every edit by "
        "_store_effect_brush_values"),
    "LevelsBrushWindow": Remembers(
        "MainWindow._operation('levels').options, stored on every edit by "
        "_store_effect_brush_values"),
    "HueSaturationBrushWindow": Remembers(
        "MainWindow._operation('hue_saturation').options, stored on every edit by "
        "_store_effect_brush_values"),
    "ChannelMixerBrushWindow": Remembers(
        "MainWindow._operation('channel_mixer').options, stored on every edit by "
        "_store_effect_brush_values"),
    "MatchColoursBrushWindow": Remembers(
        "MainWindow._operation('match_colours').options, stored on every edit by "
        "_store_effect_brush_values"),
    "DitherBrushWindow": Remembers(
        "MainWindow._operation('dither').options, stored on every edit by "
        "_store_effect_brush_values"),
    "EdgeDetectionBrushWindow": Remembers(
        "MainWindow._operation('edge_detection').options, stored on every edit by "
        "_store_effect_brush_values"),
    "WhiteBalanceBrushWindow": Remembers(
        "MainWindow._operation('white_balance').options, stored on every edit by "
        "_store_effect_brush_values"),
    "ShiftToTargetBrushWindow": Remembers(
        "MainWindow._operation('shift_to_target').options, stored on every edit by "
        "_store_effect_brush_values"),
    "ThresholdBrushWindow": Remembers(
        "MainWindow._operation('threshold').options, stored on every edit by "
        "_store_effect_brush_values"),
    "ApplyColormapBrushWindow": Remembers(
        "MainWindow._operation('apply_colormap').options, stored on every edit by "
        "_store_effect_brush_values"),
    "ApplyTranslationBrushWindow": Remembers(
        "MainWindow._operation('apply_translation').options, stored on every edit by "
        "_store_effect_brush_values"),
    "DitherDialog": _OPERATION,
    "LevelsDialog": _OPERATION,
    "HueSaturationDialog": _OPERATION,
    "ChannelMixerDialog": _OPERATION,
    "MatchColoursDialog": _OPERATION,
    "ApplyColormapDialog": Remembers(
        "the operation's stored options, except row, fade and source, "
        "which a menu open seeds from the Palette Preview dock"),
    "ApplyTranslationDialog": _OPERATION,
    "EdgeDetectionDialog": _OPERATION,
    "ShiftToTargetDialog": _OPERATION,
    "ThresholdDialog": _OPERATION,
    "WhiteBalanceDialog": _OPERATION,
    # Session memories kept on MainWindow before this module existed.
    "SelectionCommandDialog": Remembers("MainWindow._region_values"),
    "StyleTransferDialog": Remembers("MainWindow._style_transfer_settings"),
    "DisplaceDialog": Remembers(
        "MainWindow._displace_settings and _displace_source"),
    "TextureSynthesisDialog": Remembers(
        "MainWindow._texture_synthesis_settings"),
    "RecolourWizardDialog": Remembers("MainWindow._recolour_wizard_draft"),
    # Persisted, diff-only.
    "SheetPackDialog": Remembers("Settings.packer_layout"),
    "SheetSliceDialog": Remembers("Settings.slicer_grid"),
    "BrightmapDialog": Remembers("Settings.brightmap_answer"),
    "BatchSaveDialog": Remembers("Settings batch save fields"),
    "NewImageDialog": Remembers(
        "Settings.last_new_image, opened on when the "
        "new_image_open_on_last preference is on"),
    "TilingDialog": Remembers(
        "view state: canvas.symmetry and Settings.tiling_lattice"),
    "PixelAspectDialog": Remembers(
        "view state: MainWindow.pixel_aspect_choice and Settings.pixel_aspect, "
        "which the dialog opens on"),
    # Gaps this module closes.
    "GeometryDialog": Remembers("DialogMemory, keys RESIZE and CANVAS_SIZE"),
    "OffsetDialog": Remembers("DialogMemory, keys OFFSET_IMAGE and OFFSET_LAYER"),
    "ConvertToIndexedDialog": Remembers("DialogMemory, key CONVERT_TO_INDEXED"),
    "LoadPaletteDialog": Remembers("DialogMemory, key LOAD_PALETTE"),
    "ColorLookupDialog": Remembers("DialogMemory, key COLOR_LOOKUP"),
    "AlphaFromLayerDialog": Remembers("DialogMemory, key ALPHA_FROM_LAYER"),
    "JpegSaveDialog": Remembers("DialogMemory, keys SAVE_JPEG and SAVE_AVIF"),
    "WebpSaveDialog": Remembers("DialogMemory, key SAVE_WEBP"),
    # Exempt.
    "AnimationPropertiesDialog": _SHOWS_DOCUMENT,
    "ColorProfileDialog": _SHOWS_DOCUMENT,
    "OffsetsDialog": _SHOWS_DOCUMENT,
    "ImageStatsDialog": _SHOWS_DOCUMENT,
    "RecolourEntriesDialog": Exempt("its fields are entries of this palette"),
    "RegionPicker": Exempt("lists this image's colour groups, so nothing carries over"),
    "RecolourGoalDialog": Remembers(
        "the goal set up on the wizard's selected region, in WizardDraft.extras"),
    "SvgSizeDialog": Exempt("a per-file import prompt sized from the file"),
    "ArtTileDialog": Exempt("a per-file import prompt sized from the file"),
    "ColourDialog": Exempt("opens on the caller's colour by contract"),
    "SettingsDialog": _NOT_APPLYING,
    "SettingsImportDialog": _NOT_APPLYING,
    "ShortcutsDialog": _NOT_APPLYING,
    "HelpBrowserDialog": _NOT_APPLYING,
    "DialogHelpPopup": _NOT_APPLYING,
    "ThemeEditorDialog": _NOT_APPLYING,
    "CrashDialog": _NOT_APPLYING,
    "PerfTraceDialog": _NOT_APPLYING,
    "MacroDialog": _NOT_APPLYING,
    "MacroEditorDialog": _NOT_APPLYING,
    "TransferStepsDialog": _NOT_APPLYING,
    "ToolWindowDialog": _NOT_APPLYING,
    "_UncancellableDialog": _NOT_APPLYING,
}
