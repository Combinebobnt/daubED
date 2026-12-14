"""The hand-built parameter dialogs, keyed by the string an `Operation` names.

**A registry here rather than a class attribute on the operation**, for the
reason `GRADIENT_NAMES` and `ui/gradient_bars.py` are split the same way:
`ops/` is Qt-free and a test enforces it, so an operation may name a dialog
but must never be able to reach one. An import path stored on the operation
would make `ops/` responsible for a Qt module's existence, and
`tests/test_headless_import.py` walks all of `daubed.ops` with PyQt5 forced
to `None`, so a registry living there would be either empty or red.

Almost every operation wants the generated `ui/operation_dialog.py` instead,
which builds rows from the schema. A key here is for the few whose controls
are not rows: a histogram with draggable markers, a curve editor.

**The contract a dialog here must meet**, pinned structurally by a test so a
later one inherits it rather than rediscovering it:

    __init__(operation, document=None, parent=None, *, preview=None, layers=None)
    exec_() -> int
    values() -> dict

`preview` is a callable taking a preview spec or `None`, which the dialog
calls as its controls move. The window clears it in a `finally`, so a dialog
never has to unwind its own preview on the reject path.

Run with `exec_()` the dialog is modal, and may count from the image once.
Every dialog here also opens modeless, as the Effect Brush's settings window
(`ui/effect_brush_settings.py`'s `BRUSH_WINDOWS`), where the image can move
while it is open: that window renews what was counted and the snapshots
below through `ui/brush_host.py`'s `BrushHost`, which each one inherits. A
dialog registered here with no window class (an addon's) opens modally from
Effect Brush Settings too.

`layers` is the indices of the selected layers a run will cover, or None for
the active layer alone. The dialog passes it to its `preview_for` call, so
the preview shows every layer OK will write; its readouts (a histogram, an
Auto button) stay on the active layer.

`MainWindow.operation_dialog` also gives Levels `gamma_numbering`, Edge
Detection a `primary` swatch snapshot, Dither `primary` and `secondary`
RGBA snapshots, Threshold both as RGBA or literal indices, White Balance, Shift to
Target, Hue / Saturation and Levels `pick` only for the live document, Hue /
Saturation `aim=False` from Effect Brush Settings, and Match Colours `sources`, the
`SourceChoice` rows of the live document's other images and layers.
Apply Colormap gets `recent` (the window's recently applied colormap files),
`remember` (called with a file applied from), `light` (the Palette Preview
dock's Light toggle, off while it is open), `bakes`, True on a menu run so
OK leaves Light off, and `dock`, the dock itself; a fresh menu open (not a
reopen) adds `colormap_seed`, the dock's `LightState`.
Apply Translation gets `light`, `cycle` (the dock's Light and Cycle toggles,
both off while it is open and put back on OK and Cancel alike) and `dock`.
Both also take `modes`, a hold on those toggles handed over by the Effect
Brush window they replace, in place of taking their own.
Other dialogs need not accept them.
"""

from __future__ import annotations

from daubed.ui.apply_colormap_dialog import ApplyColormapDialog
from daubed.ui.apply_translation_dialog import ApplyTranslationDialog
from daubed.ui.channel_mixer_dialog import ChannelMixerDialog
from daubed.ui.dither_dialog import DitherDialog
from daubed.ui.edge_detection_dialog import EdgeDetectionDialog
from daubed.ui.hue_saturation_dialog import HueSaturationDialog
from daubed.ui.levels_dialog import LevelsDialog
from daubed.ui.match_colours_dialog import MatchColoursDialog
from daubed.ui.shift_to_target_dialog import ShiftToTargetDialog
from daubed.ui.threshold_dialog import ThresholdDialog
from daubed.ui.white_balance_dialog import WhiteBalanceDialog

#: `{key: dialog class}`. A test pins this equal to the set of `dialog` keys
#: the registered operations declare, so neither side can gain an entry the
#: other has never heard of.
CUSTOM_DIALOGS: dict[str, type] = {
    "apply_colormap": ApplyColormapDialog,
    "apply_translation": ApplyTranslationDialog,
    "channel_mixer": ChannelMixerDialog,
    "dither": DitherDialog,
    "edge_detection": EdgeDetectionDialog,
    "hue_saturation": HueSaturationDialog,
    "levels": LevelsDialog,
    "match_colours": MatchColoursDialog,
    "shift_to_target": ShiftToTargetDialog,
    "threshold": ThresholdDialog,
    "white_balance": WhiteBalanceDialog,
}


def dialog_for(key: str) -> type:
    """The dialog class `key` names.

    **Raises rather than falling back to the generated dialog.** A silent
    fallback would open a form of plain spin boxes and read as the custom
    dialog "not working", which is a much longer trip to the cause than a
    `KeyError` naming the key that was asked for.
    """
    try:
        return CUSTOM_DIALOGS[key]
    except KeyError:
        raise KeyError(f"no custom dialog registered under {key!r}") from None
