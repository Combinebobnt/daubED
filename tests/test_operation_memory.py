"""Operation dialogs reopen on the values last applied, undo included.

Operations already keep their stored options for the session, so this pins
that every custom dialog (and the generated one) actually opens on them when
the menu builds it after an undo, rather than on its schema defaults. Seed
options that reroll on open are left out, and so are Apply Colormap's row,
fade and source, which a fresh menu open takes from the Palette Preview dock.
"""

from __future__ import annotations

import numpy as np
import pytest
from PyQt5.QtWidgets import QDialogButtonBox

from daubed.core.document import Document
from daubed.core.geometry import Size
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.ui.custom_dialogs import CUSTOM_DIALOGS
from tests.test_match_colours import _warm_reference

SIZE = Size(16, 16)


def _rgba() -> Document:
    rng = np.random.default_rng(502)
    pixels = rng.integers(0, 256, (SIZE.h, SIZE.w, 4), dtype=np.uint8)
    pixels[..., 3] = 255
    return Document(size=SIZE, kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels, name="L0")])


def _indexed() -> Document:
    entries = np.zeros((256, 4), dtype=np.uint8)
    entries[:, 0] = np.arange(256)
    entries[:, 3] = 255
    pixels = np.arange(SIZE.h * SIZE.w, dtype=np.uint8).reshape(SIZE.h, SIZE.w)
    return Document(
        size=SIZE, kind=PixelKind.INDEX8, layers=[Layer(pixels=pixels, name="L0")],
        palette=Palette(entries=entries),
    )


#: `{operation: (document factory, values applied)}`, one hand-picked
#: non-default value per dialog, plus one generated-dialog operation.
CASES = {
    "apply_colormap": (_indexed, {"onto_transparent": "leave"}),
    "apply_translation": (_indexed, {"translation": "10:10=11:11", "engine": "uzdoom"}),
    "channel_mixer": (_rgba, {"red_red": 50}),
    "dither": (_rgba, {"levels": 3}),
    "edge_detection": (_rgba, {"threshold": 40}),
    "hue_saturation": (_rgba, {"hue": 30}),
    "levels": (_rgba, {"rgb_in_black": 20}),
    "match_colours": (_rgba, {"reference": _warm_reference(), "strength": 60}),
    "shift_to_target": (_rgba, {"match_saturation": True, "saturation": 70}),
    "threshold": (_rgba, {"cutoff": 90}),
    "white_balance": (_rgba, {"temperature": 20.0}),
    "posterize": (_rgba, None),
}


def test_every_custom_dialog_has_a_case():
    assert {name for name in CASES if name != "posterize"} == set(CUSTOM_DIALOGS)


@pytest.mark.parametrize("name", sorted(CASES))
def test_the_menu_dialog_reopens_on_the_applied_values_after_undo(window, name):
    factory, values = CASES[name]
    window._adopt_document(factory(), None, append=True)
    operation = window._operation(name)
    if values is None:
        # The generated dialog: the first int option, moved off its default.
        option = next(o for o in operation.options_schema() if isinstance(o.default, int)
                      and not isinstance(o.default, bool) and o.maximum > o.default)
        values = {option.name: option.default + 1}
    assert all(operation.option(key) != value for key, value in values.items())
    assert window._apply_operation(name, values)
    window.undo()

    dialog = window.operation_dialog(
        operation, window._document, window, preview=lambda _spec: None,
        applies=True, fresh=True,
    )
    try:
        schema = {option.name: option for option in operation.options_schema()}
        shown = dialog.values()
        for key, value in values.items():
            assert shown[key] == schema[key].clamp(value), key
    finally:
        dialog.reject()
        dialog.deleteLater()


def test_match_colours_restore_defaults_returns_to_the_schema_defaults(window):
    window._adopt_document(_rgba(), None, append=True)
    operation = window._operation("match_colours")
    assert window._apply_operation(
        "match_colours", {"reference": _warm_reference(), "strength": 60}
    )
    dialog = window.operation_dialog(
        operation, window._document, window, preview=lambda _spec: None, applies=True, fresh=True,
    )
    try:
        buttons = dialog.findChild(QDialogButtonBox)
        assert dialog.values()["strength"] == 60
        buttons.button(QDialogButtonBox.RestoreDefaults).click()
        defaults = {option.name: option.default for option in operation.options_schema()}
        assert dialog.values() == defaults
        assert not buttons.button(QDialogButtonBox.Ok).isEnabled()
        # Only the widgets move: the stored options wait for the next OK.
        assert operation.option("strength") == 60
    finally:
        dialog.reject()
        dialog.deleteLater()
