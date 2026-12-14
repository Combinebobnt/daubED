"""The operations registry, and its three callers on the plain `RgbTransform`
seam: Invert Colours, Brightness/Contrast and Hue/Saturation.

Qt-free throughout, like `daubed.ops` itself: every test here builds a plain
`Document` and drives `apply` with a literal `dict`, never a window.
"""

from __future__ import annotations

import colorsys
import hashlib
import inspect
import math

import numpy as np
import pytest

from daubed.core.document import Document
from daubed.core.geometry import Rect, Size
from daubed.core.history.parametric import ParametricItem
from daubed.core.history.snapshot import SnapshotItem
from daubed.core.layer import Layer, PixelKind
from daubed.core.palette import Palette
from daubed.core.palette_ops import (
    CHROMA_RAMP,
    DEFAULT_RANGE_BOUNDS,
    RANGE_NAMES,
    HueRangeBounds,
    HueRangeEdit,
    hsl_shift_ranges_rgb,
    hsl_shift_rgb,
    hue_range_weights,
)
from daubed.core.selection import Selection
from daubed.ops.base import MENU_ADJUSTMENTS, MENU_EFFECTS, Availability, Operation
from daubed.ops.brightness_contrast import (
    CONTRAST_RANGE,
    METHOD_PER_CHANNEL,
    METHOD_TOGETHER,
    BrightnessContrastOperation,
    adjust,
)
from daubed.ops.hue_saturation import HueSaturationOperation, option_name
from daubed.ops.hue_saturation import adjust as hue_saturation_adjust
from daubed.ops.invert import InvertOperation, invert
from daubed.ops.macro import Macro, MacroStep, replay
from daubed.ops.palette_space import unchanged
from tests import hue_saturation_reference
from tests.ops_fixtures import (
    RowFillOperation,
    assert_blended_through,
    half_feathered_selection,
    indexed_doc,
    multi_layer_indexed_doc,
    opaque_rgba_doc,
    rgba_doc,
)

# `adversarial_palette`/`indexed_doc`/`rgba_doc` now live in `ops_fixtures.py`,
# shared with `test_json_op.py`'s LUT-vs-builtin cross-check: see that
# module's docstring for why the fixture has to be identical, not merely
# similar, for the control to mean anything.


# ----------------------------------------------------------------------
# Operation / Availability protocol
# ----------------------------------------------------------------------


def test_availability_defaults_to_enabled_with_no_reason():
    assert Availability(True) == Availability(True, "")


def test_availability_is_re_exported_from_core_rather_than_copied():
    """`tools/base.py` re-exports the same object for the Eraser's own
    `Tool.availability`. A second `Availability` would compare unequal to the
    first, and every caller comparing one against the other would start
    answering a different question, silently."""
    from daubed.core.availability import Availability as CoreAvailability

    assert Availability is CoreAvailability


def test_operation_cannot_be_instantiated_without_apply():
    with pytest.raises(TypeError):
        Operation()


# ----------------------------------------------------------------------
# can_run: a locked or hidden layer the operation would write refuses it
# ----------------------------------------------------------------------


class _UndeclaredOperation(Operation):
    """What a `.py` addon looks like when it says nothing about what it
    writes."""

    name = "undeclared"
    title = "Undeclared"
    menu = MENU_EFFECTS
    status_tip = "Writes the active layer."

    def apply(self, document, values) -> bool:
        return False


def test_can_run_refuses_a_locked_active_layer_with_the_tools_wording():
    document = rgba_doc()
    document.active_layer.locked = True
    assert InvertOperation().can_run(document) == Availability(False, "L0 is locked.")


def test_can_run_refuses_a_hidden_active_layer_with_the_tools_wording():
    document = rgba_doc()
    document.active_layer.visible = False
    assert InvertOperation().can_run(document) == Availability(False, "L0 is hidden.")


def test_can_run_allows_an_unlocked_visible_layer():
    assert InvertOperation().can_run(rgba_doc()) == Availability(True)


def test_an_availability_refusal_wins_over_a_lock():
    """Unlocking would not help, so the document-shaped reason is the one
    worth showing."""

    class Refusing(_UndeclaredOperation):
        def availability(self, document):
            return Availability(False, "Not on this document.")

    document = rgba_doc()
    document.active_layer.locked = True
    assert Refusing().can_run(document) == Availability(False, "Not on this document.")


def test_an_indexed_palette_adjustment_runs_on_a_locked_layer_and_edits_the_palette():
    """A palette edit is not a pixel write, and a lock guards pixels only."""
    document = multi_layer_indexed_doc()
    document.active_layer.locked = True
    pixels_before = [layer.pixels.copy() for layer in document.layers]
    palette_before = document.palette

    operation = InvertOperation()
    assert operation.can_run(document) == Availability(True)
    assert operation.apply(document, operation.options) is True

    assert document.palette != palette_before
    for layer, before in zip(document.layers, pixels_before):
        np.testing.assert_array_equal(layer.pixels, before)


@pytest.mark.parametrize("indexed", [False, True], ids=["truecolour", "indexed"])
def test_an_undeclared_operation_guards_the_active_layer(indexed):
    """The safe default for an addon that says nothing, on an indexed image
    too: guessing it only touches the palette would let it write a lock."""
    document = multi_layer_indexed_doc() if indexed else rgba_doc()
    document.active_layer.locked = True
    reason = f"{document.active_layer.name} is locked."
    assert _UndeclaredOperation().can_run(document) == Availability(False, reason)


def test_every_palette_space_operation_declares_so_and_no_other_does():
    """An adjustment going through the shared palette-space seams edits only
    the palette on an indexed image. Undeclared, the next one added would
    refuse a locked indexed layer for no reason; declared without the seam,
    an operation would write a lock. Quantize calls the seam for its
    truecolour branch only, since it refuses an indexed image."""
    import re
    import sys

    from daubed.ops import (
        OPERATION_REGISTRY,
        OPERATIONS,
        WRITES_ACTIVE,
        WRITES_PALETTE_ON_INDEXED,
    )

    seam_call = re.compile(r"\bapply_(rgb|alpha)_transform\(")
    wrong = []
    for name in OPERATION_REGISTRY.builtin_names():
        cls = OPERATIONS[name]
        source = inspect.getsource(sys.modules[cls.apply.__module__])
        expected = (
            WRITES_PALETTE_ON_INDEXED
            if seam_call.search(source) and name != "quantize"
            else WRITES_ACTIVE
        )
        if cls.writes != expected:
            wrong.append((name, cls.writes))
    assert wrong == []
    assert OPERATIONS["invert"].writes == WRITES_PALETTE_ON_INDEXED, "the guard saw the seam"


# ----------------------------------------------------------------------
# The registry
# ----------------------------------------------------------------------


def test_the_ninety_one_builtins_are_sealed_in_declared_order():
    from daubed.ops import OPERATION_REGISTRY

    assert OPERATION_REGISTRY.sealed is True
    assert OPERATION_REGISTRY.builtin_names() == (
        "alpha_threshold",
        "apply_colormap",
        "apply_translation",
        "auto_contrast",
        "auto_level",
        "auto_level_midtones",
        "black_and_white",
        "black_and_white_mix",
        "brightness_contrast",
        "channel_mixer",
        "color_balance",
        "colorize",
        "colour_key",
        "colour_to_alpha",
        "curves",
        "exposure",
        "gradient_map",
        "hue_saturation",
        "invert",
        "levels",
        "luma_alpha",
        "match_colours",
        "metallize",
        "posterize",
        "remove_background",
        "sepia",
        "set_alpha_max",
        "shadows_highlights",
        "shift_to_target",
        "threshold",
        "tint",
        "vibrance",
        "white_balance",
        "perspective_3d",
        "noise",
        "antialias",
        "bleed_edges",
        "blur",
        "box_blur",
        "clouds",
        "crystallize",
        "dents",
        "despeckle",
        "dither",
        "drop_shadow",
        "edge_detection",
        "emboss",
        "bevel",
        "extremes_gradient",
        "feather",
        "frame_jitter",
        "frosted_glass",
        "glow",
        "frame_gradient_map",
        "frame_hue_shift",
        "kaleidoscope",
        "seamless",
        "local_contrast",
        "median",
        "morphology",
        "motion_blur",
        "normal_map",
        "oil_paint",
        "outline",
        "panel_shift",
        "pastel",
        "pixelate",
        "polar_coordinates",
        "quantize",
        "radial_blur",
        "reduce_noise",
        "rgb_split",
        "scatter",
        "sharpen",
        "jitter",
        "simplify_regions",
        "sine_wave",
        "skew",
        "smart_fill",
        "relight",
        "surface_blur",
        "swirl",
        "twist",
        "vanishing_point",
        "vignette",
        "wobble",
        "zoom_blur",
        "grid",
        "checkerboard",
        "stripes",
        "maze",
    )
    assert OPERATION_REGISTRY.addon_names() == ()


#: Every builtin's submenu, written out rather than read from the registry so
#: a builtin cannot move submenu without a visible edit here. Literal labels,
#: not the `CATEGORY_*` constants, so renaming a constant is caught too.
BUILTIN_CATEGORIES = {
    "alpha_threshold": "Alpha",
    "colour_key": "Alpha",
    "colour_to_alpha": "Alpha",
    "luma_alpha": "Alpha",
    "remove_background": "Alpha",
    "set_alpha_max": "Alpha",
    "apply_colormap": "Colour",
    "apply_translation": "Colour",
    "black_and_white": "Colour",
    "black_and_white_mix": "Colour",
    "channel_mixer": "Colour",
    "color_balance": "Colour",
    "colorize": "Colour",
    "gradient_map": "Colour",
    "hue_saturation": "Colour",
    "invert": "Colour",
    "match_colours": "Colour",
    "shift_to_target": "Colour",
    "metallize": "Colour",
    "sepia": "Colour",
    "tint": "Colour",
    "vibrance": "Colour",
    "white_balance": "Colour",
    "auto_contrast": "Tone",
    "auto_level": "Tone",
    "auto_level_midtones": "Tone",
    "brightness_contrast": "Tone",
    "curves": "Tone",
    "exposure": "Tone",
    "levels": "Tone",
    "posterize": "Tone",
    "shadows_highlights": "Tone",
    "threshold": "Tone",
    "antialias": "Blur and Sharpen",
    "blur": "Blur and Sharpen",
    "box_blur": "Blur and Sharpen",
    "despeckle": "Noise",
    "simplify_regions": "Noise",
    "local_contrast": "Blur and Sharpen",
    "median": "Noise",
    "motion_blur": "Blur and Sharpen",
    "radial_blur": "Blur and Sharpen",
    "reduce_noise": "Noise",
    "sharpen": "Blur and Sharpen",
    "surface_blur": "Blur and Sharpen",
    "zoom_blur": "Blur and Sharpen",
    "perspective_3d": "Distort",
    "dents": "Distort",
    "frosted_glass": "Distort",
    "panel_shift": "Distort",
    "rgb_split": "Distort",
    "jitter": "Distort",
    "kaleidoscope": "Distort",
    "sine_wave": "Distort",
    "skew": "Distort",
    "swirl": "Distort",
    "twist": "Distort",
    "vanishing_point": "Distort",
    "wobble": "Distort",
    "bleed_edges": "Edges",
    "drop_shadow": "Edges",
    "edge_detection": "Edges",
    "feather": "Edges",
    "glow": "Edges",
    "morphology": "Edges",
    "outline": "Edges",
    "frame_gradient_map": "Animation",
    "frame_hue_shift": "Animation",
    "frame_jitter": "Animation",
    "noise": "Noise",
    "clouds": "Render",
    "scatter": "Noise",
    "grid": "Render",
    "checkerboard": "Render",
    "stripes": "Render",
    "maze": "Render",
    "crystallize": "Stylize",
    "dither": "Stylize",
    "emboss": "Stylize",
    "bevel": "Stylize",
    "extremes_gradient": "Stylize",
    "oil_paint": "Stylize",
    "pastel": "Stylize",
    "pixelate": "Stylize",
    "polar_coordinates": "Distort",
    "quantize": "Stylize",
    "vignette": "Stylize",
    "seamless": "Texture",
    "normal_map": "Texture",
    "smart_fill": "Texture",
    "relight": "Texture",
}


def test_every_builtin_sits_in_the_submenu_that_was_decided():
    from daubed.ops import OPERATION_REGISTRY, OPERATIONS

    actual = {name: OPERATIONS[name].category for name in OPERATION_REGISTRY.builtin_names()}
    assert actual == BUILTIN_CATEGORIES


def test_the_builtin_category_constants_are_exported_for_addons():
    import daubed.ops as ops

    exported = {
        getattr(ops, name) for name in ops.__all__ if name.startswith("CATEGORY_")
    }
    assert exported == set(BUILTIN_CATEGORIES.values())


#: Every builtin and the icon it wears. Written out for the same reason as
#: `BUILTIN_CATEGORIES`. No builtin is text-only: see the test below.
BUILTIN_ICONS = {
    "alpha_threshold": "adjust-alpha-threshold",
    "apply_colormap": "adjust-apply-colormap",
    "apply_translation": "adjust-apply-translation",
    "auto_contrast": "adjust-auto-contrast",
    "auto_level": "adjust-auto-level",
    "auto_level_midtones": "adjust-auto-level-midtones",
    "black_and_white": "adjust-black-and-white",
    "black_and_white_mix": "adjust-black-and-white-mix",
    "brightness_contrast": "adjust-brightness-contrast",
    "color_balance": "adjust-color-balance",
    "colorize": "adjust-colorize",
    "colour_key": "adjust-colour-key",
    "colour_to_alpha": "adjust-colour-to-alpha",
    "curves": "adjust-curves",
    "gradient_map": "adjust-gradient-map",
    "hue_saturation": "adjust-hue-saturation",
    "invert": "adjust-invert",
    "levels": "adjust-levels",
    "metallize": "adjust-metallize",
    "posterize": "adjust-posterize",
    "remove_background": "adjust-remove-background",
    "sepia": "adjust-sepia",
    "set_alpha_max": "adjust-set-alpha-max",
    "threshold": "adjust-threshold",
    "channel_mixer": "adjust-channel-mixer",
    "luma_alpha": "adjust-luma-alpha",
    "match_colours": "adjust-match-colours",
    "shift_to_target": "adjust-shift-to-target",
    "tint": "adjust-tint",
    "exposure": "adjust-exposure",
    "shadows_highlights": "adjust-shadows-highlights",
    "vibrance": "adjust-vibrance",
    "white_balance": "adjust-white-balance",
    "local_contrast": "effect-local-contrast",
    "vignette": "effect-vignette",
    "antialias": "effect-antialias",
    "bleed_edges": "effect-bleed-edges",
    "blur": "effect-blur",
    "box_blur": "effect-box-blur",
    "motion_blur": "effect-motion-blur",
    "radial_blur": "effect-radial-blur",
    "reduce_noise": "effect-reduce-noise",
    "zoom_blur": "effect-zoom-blur",
    "clouds": "effect-clouds",
    "crystallize": "effect-crystallize",
    "dents": "effect-dents",
    "despeckle": "effect-despeckle",
    "simplify_regions": "effect-simplify-regions",
    "dither": "effect-dither",
    "drop_shadow": "effect-drop-shadow",
    "edge_detection": "effect-edge-detection",
    "emboss": "effect-emboss",
    "bevel": "effect-bevel",
    "extremes_gradient": "effect-extremes-gradient",
    "feather": "effect-feather",
    "frame_gradient_map": "effect-frame-gradient-map",
    "frame_hue_shift": "effect-frame-hue-shift",
    "frame_jitter": "effect-frame-jitter",
    "frosted_glass": "effect-frosted-glass",
    "glow": "effect-glow",
    "median": "effect-median",
    "morphology": "effect-morphology",
    "noise": "effect-noise",
    "normal_map": "effect-normal-map",
    "oil_paint": "effect-oil-paint",
    "outline": "effect-outline",
    "pastel": "effect-pastel",
    "pixelate": "effect-pixelate",
    "polar_coordinates": "effect-polar-coordinates",
    "quantize": "effect-quantize",
    "scatter": "effect-scatter",
    "seamless": "effect-seamless",
    "sharpen": "effect-sharpen",
    "smart_fill": "effect-smart-fill",
    "relight": "effect-relight",
    "surface_blur": "effect-surface-blur",
    "panel_shift": "effect-panel-shift",
    "rgb_split": "effect-rgb-split",
    "jitter": "effect-jitter",
    "kaleidoscope": "effect-kaleidoscope",
    "perspective_3d": "effect-perspective-3d",
    "sine_wave": "effect-sine-wave",
    "skew": "effect-skew",
    "swirl": "effect-swirl",
    "twist": "effect-twist",
    "vanishing_point": "effect-vanishing-point",
    "wobble": "effect-wobble",
    "grid": "effect-grid",
    "checkerboard": "effect-checkerboard",
    "stripes": "effect-stripes",
    "maze": "effect-maze",
}


def test_every_builtin_wears_the_icon_that_was_decided():
    """Builtins skip the registry's icon check, so this is theirs. Both
    directions: a builtin that lost its icon and one that gained an unplanned
    one each fail."""
    from daubed.ops import OPERATION_REGISTRY, OPERATIONS

    actual = {name: OPERATIONS[name].icon for name in OPERATION_REGISTRY.builtin_names()}
    assert actual == BUILTIN_ICONS


def test_every_builtin_icon_is_a_known_name_and_none_is_shared():
    from daubed.core.icon_names import ICON_NAMES
    from daubed.ops import OPERATION_REGISTRY, OPERATIONS

    icons = [OPERATIONS[name].icon for name in OPERATION_REGISTRY.builtin_names()]
    named = [icon for icon in icons if icon]
    assert all(icon in ICON_NAMES for icon in named), named
    assert len(set(named)) == len(named)


def test_every_builtin_declares_an_icon():
    """A new builtin with no artwork is a bare row among iconed neighbours in
    its menu, so `BUILTIN_ICONS` may not pin `""` for one either."""
    from daubed.ops import OPERATION_REGISTRY, OPERATIONS

    bare = [name for name in OPERATION_REGISTRY.builtin_names() if not OPERATIONS[name].icon]
    assert bare == []


def test_the_base_class_defaults_to_no_category():
    assert Operation.category == ""


def test_operations_is_the_registry_view():
    from daubed.ops import OPERATION_REGISTRY, OPERATIONS

    assert tuple(OPERATIONS) == OPERATION_REGISTRY.names()
    for name, cls in OPERATIONS.items():
        assert OPERATION_REGISTRY.get(name) is cls
        assert cls.name == name


def test_operations_cannot_be_written_to():
    from daubed.ops import OPERATIONS

    with pytest.raises(TypeError):
        OPERATIONS["stub"] = object


def test_every_builtin_carries_a_title_and_a_status_tip():
    from daubed.ops import OPERATIONS

    for name, cls in OPERATIONS.items():
        assert cls.title.strip(), name
        assert cls.status_tip.strip(), name


# ----------------------------------------------------------------------
# The long_running contract: a `progress` parameter iff `long_running`
# ----------------------------------------------------------------------


def _progress_contract_breach(cls) -> str | None:
    """Why `cls` breaks the `long_running` contract, or None if it keeps it.

    Checked in both directions, since one direction alone leaves the other
    hole open: a long-running `apply` with no `progress` can never report or
    be cancelled, and a `progress` on an ordinary one is never passed and
    reads as support that is not there. An optional `progress` counts as a
    breach too, because a default is how a slow operation ends up silently
    never reporting.
    """
    progress = inspect.signature(cls.apply).parameters.get("progress")
    if cls.long_running:
        if progress is None:
            return "long_running, but apply takes no progress parameter"
        if progress.default is not inspect.Parameter.empty:
            return "long_running, but apply's progress parameter is optional"
    elif progress is not None:
        return "apply takes a progress parameter, but the class is not long_running"
    return None


def _throwaway(long_running: bool, apply):
    return type(
        "Throwaway",
        (Operation,),
        {"name": "throwaway", "long_running": long_running, "apply": apply},
    )


def test_every_registered_operation_keeps_the_long_running_contract():
    from daubed.ops import OPERATIONS

    breaches = {
        name: breach
        for name, cls in OPERATIONS.items()
        if (breach := _progress_contract_breach(cls)) is not None
    }
    assert breaches == {}


def test_the_base_class_defaults_to_not_long_running():
    assert Operation.long_running is False


def test_a_long_running_operation_that_takes_progress_keeps_the_contract():
    assert _progress_contract_breach(RowFillOperation) is None


def test_a_long_running_operation_without_a_progress_parameter_breaks_it():
    cls = _throwaway(True, lambda self, document, values: False)
    assert _progress_contract_breach(cls) is not None


def test_an_ordinary_operation_declaring_a_progress_parameter_breaks_it():
    cls = _throwaway(False, lambda self, document, values, progress: False)
    assert _progress_contract_breach(cls) is not None


def test_a_long_running_operation_with_an_optional_progress_breaks_it():
    cls = _throwaway(True, lambda self, document, values, progress=None: False)
    assert _progress_contract_breach(cls) is not None


def _late(name="late", **attributes):
    return type(f"Late_{name}", (), {"name": name, **attributes})


def test_an_operation_filed_after_the_seal_is_refused_without_a_status_tip():
    from daubed.ops import IncompleteOperationError, OperationRegistry

    registry = OperationRegistry("operation")
    registry.register(_late(name="incumbent", title="Incumbent", status_tip="Does a thing."))
    registry.seal_builtins()
    with pytest.raises(IncompleteOperationError, match="status_tip"):
        registry.register(_late(title="Late", status_tip=""))
    assert registry.addon_names() == ()


def test_an_operation_filed_after_the_seal_is_refused_without_a_title():
    from daubed.ops import IncompleteOperationError, OperationRegistry

    registry = OperationRegistry("operation")
    registry.register(_late(name="incumbent", title="Incumbent", status_tip="Does a thing."))
    registry.seal_builtins()
    with pytest.raises(IncompleteOperationError, match="title"):
        registry.register(_late(title="", status_tip="Does a thing."))


def test_a_complete_operation_is_accepted_after_the_seal():
    from daubed.ops import OperationRegistry

    registry = OperationRegistry("operation")
    registry.register(_late(name="incumbent", title="Incumbent", status_tip="Does a thing."))
    registry.seal_builtins()
    registry.register(
        _late(title="Late", status_tip="Does a thing.", menu=MENU_ADJUSTMENTS)
    )
    assert registry.addon_names() == ("late",)


def test_an_operation_filed_after_the_seal_is_refused_without_a_menu():
    """The third guard member, added alongside `title` and `status_tip`
    rather than left for whenever an addon could reach this path: a `.json`
    operation is the first thing that can.
    """
    from daubed.ops import IncompleteOperationError, OperationRegistry

    registry = OperationRegistry("operation")
    registry.register(_late(name="incumbent", title="Incumbent", status_tip="Does a thing."))
    registry.seal_builtins()
    with pytest.raises(IncompleteOperationError, match="menu"):
        registry.register(_late(title="Late", status_tip="Does a thing."))
    assert registry.addon_names() == ()


def test_an_operation_filed_after_the_seal_is_refused_with_an_unrecognised_menu():
    """Not just absent: a typo'd or made-up menu value is the same failure,
    since either one renders in neither menu with nothing to say why."""
    from daubed.ops import IncompleteOperationError, OperationRegistry

    registry = OperationRegistry("operation")
    registry.register(_late(name="incumbent", title="Incumbent", status_tip="Does a thing."))
    registry.seal_builtins()
    with pytest.raises(IncompleteOperationError, match="menu"):
        registry.register(
            _late(title="Late", status_tip="Does a thing.", menu="adjustment")
        )
    assert registry.addon_names() == ()


def test_an_operation_filed_after_the_seal_is_accepted_with_the_effects_menu():
    """The other recognised value, so the guard is a membership check rather
    than a disguised equality against `MENU_ADJUSTMENTS` alone."""
    from daubed.ops import OperationRegistry

    registry = OperationRegistry("operation")
    registry.register(_late(name="incumbent", title="Incumbent", status_tip="Does a thing."))
    registry.seal_builtins()
    registry.register(_late(title="Late", status_tip="Does a thing.", menu=MENU_EFFECTS))
    assert registry.addon_names() == ("late",)


@pytest.mark.parametrize("category", [5, None, b"Edges", ("Edges",)])
def test_an_operation_filed_after_the_seal_is_refused_with_a_non_string_category(category):
    from daubed.ops import IncompleteOperationError, OperationRegistry

    registry = OperationRegistry("operation")
    registry.register(_late(name="incumbent", title="Incumbent", status_tip="Does a thing."))
    registry.seal_builtins()
    with pytest.raises(IncompleteOperationError, match="category"):
        registry.register(
            _late(
                title="Late",
                status_tip="Does a thing.",
                menu=MENU_EFFECTS,
                category=category,
            )
        )
    assert registry.addon_names() == ()


@pytest.mark.parametrize("category", ["", "Edges", "A Label No Builtin Uses"])
def test_an_operation_filed_after_the_seal_is_accepted_with_any_string_category(category):
    """Empty is a top-level row, and an unknown label opens its own submenu:
    open labels, so neither is refused."""
    from daubed.ops import OperationRegistry

    registry = OperationRegistry("operation")
    registry.register(_late(name="incumbent", title="Incumbent", status_tip="Does a thing."))
    registry.seal_builtins()
    registry.register(
        _late(title="Late", status_tip="Does a thing.", menu=MENU_EFFECTS, category=category)
    )
    assert registry.addon_names() == ("late",)


def test_the_base_class_defaults_to_no_icon():
    assert Operation.icon == ""


def _sealed_registry():
    from daubed.ops import OperationRegistry

    registry = OperationRegistry("operation")
    registry.register(_late(name="incumbent", title="Incumbent", status_tip="Does a thing."))
    registry.seal_builtins()
    return registry


def _late_with(**attributes):
    """A late operation complete in every way `icon` is not."""
    return _late(title="Late", status_tip="Does a thing.", menu=MENU_EFFECTS, **attributes)


def _assert_icon_refused(icon, match):
    from daubed.ops import IncompleteOperationError

    registry = _sealed_registry()
    with pytest.raises(IncompleteOperationError, match=match) as caught:
        registry.register(_late_with(icon=icon))
    assert "'late'" in str(caught.value)
    assert registry.addon_names() == ()


def _assert_icon_accepted(**attributes):
    registry = _sealed_registry()
    registry.register(_late_with(**attributes))
    assert registry.addon_names() == ("late",)


@pytest.mark.parametrize("icon", ["", "file-open", "layer-add"])
def test_an_operation_filed_after_the_seal_is_accepted_with_no_icon_or_a_known_name(icon):
    _assert_icon_accepted(icon=icon)


def test_an_operation_with_no_icon_attribute_at_all_is_accepted():
    """Absent reads as the base class's own empty default, so an addon class
    that never mentions icons, which is every addon written so far, loads."""
    _assert_icon_accepted()


@pytest.mark.parametrize("icon", ["file-opne", "File-Open", " file-open", "addon", "tool-pen"])
def test_an_operation_filed_after_the_seal_is_refused_with_an_unknown_icon_name(icon):
    """The vocabulary is closed and the renderer raises on anything outside
    it, so an unknown name is refused here, with the operation's name on it,
    rather than as a `KeyError` from inside menu construction."""
    _assert_icon_refused(icon, "not a known icon name")


@pytest.mark.parametrize("icon", [None, 5, b"file-open", ("file-open",)])
def test_an_operation_filed_after_the_seal_is_refused_with_a_non_string_icon(icon):
    _assert_icon_refused(icon, "must be a string")


def test_an_addon_icon_naming_a_valid_png_is_accepted(write_png_icon):
    _assert_icon_accepted(icon=f"addon:{write_png_icon()}")


def test_an_addon_icon_naming_a_missing_file_is_refused(tmp_path):
    _assert_icon_refused(f"addon:{tmp_path / 'absent.png'}", "does not exist")


def test_an_addon_icon_naming_a_file_that_is_not_a_png_is_refused(tmp_path):
    path = tmp_path / "icon.png"
    path.write_bytes(b"GIF89a" + b"\x00" * 40)
    _assert_icon_refused(f"addon:{path}", "not a PNG")


def test_an_addon_icon_declaring_an_oversize_png_is_refused(write_png_icon):
    """A 24-byte file that only *claims* 100000x100000: refusing it must cost
    the header read and nothing proportional to the claim."""
    path = write_png_icon(width=100000, height=100000, header_only=True)
    _assert_icon_refused(f"addon:{path}", "100000x100000")


@pytest.mark.parametrize("rest", ["", "icon.png", "relative/icon.png"])
def test_an_addon_icon_with_no_absolute_path_is_refused(rest):
    _assert_icon_refused(f"addon:{rest}", "absolute path")


# ----------------------------------------------------------------------
# menu_layout: grouping a menu's operations into submenus
# ----------------------------------------------------------------------


def _labels(menu_key):
    from daubed.ops import menu_layout

    submenus, _top_level = menu_layout(menu_key)
    return [label for label, _names in submenus]


def _submenu(menu_key, label):
    from daubed.ops import menu_layout

    submenus, _top_level = menu_layout(menu_key)
    matches = [names for shown, names in submenus if shown == label]
    assert len(matches) == 1, submenus
    return matches[0]


def test_menu_layout_groups_the_builtins_as_decided():
    from daubed.ops import OPERATIONS, menu_layout

    for menu_key in (MENU_ADJUSTMENTS, MENU_EFFECTS):
        submenus, top_level = menu_layout(menu_key)
        assert top_level == ()
        for label, names in submenus:
            for name in names:
                assert OPERATIONS[name].menu == menu_key
                assert BUILTIN_CATEGORIES[name] == label


def test_menu_layout_sorts_submenus_alphabetically_not_by_registration():
    """Add Noise registers first among the Effects, so registration order
    would open the menu with Render."""
    assert _labels(MENU_ADJUSTMENTS) == ["Alpha", "Colour", "Tone"]
    assert _labels(MENU_EFFECTS) == [
        "Animation",
        "Blur and Sharpen",
        "Distort",
        "Edges",
        "Noise",
        "Render",
        "Stylize",
        "Texture",
    ]


def test_menu_layout_sorts_an_addon_label_in_ignoring_case(register_addon_operation):
    register_addon_operation(name="lower", menu=MENU_EFFECTS, category="frames")
    assert _labels(MENU_EFFECTS) == [
        "Animation",
        "Blur and Sharpen",
        "Distort",
        "Edges",
        "frames",
        "Noise",
        "Render",
        "Stylize",
        "Texture",
    ]


def test_menu_layout_keeps_registration_order_inside_a_submenu(register_addon_operation):
    """Not alphabetical by name or title: an addon's `aaa` registers last and
    stays last, after the builtins already in Edges."""
    register_addon_operation(name="aaa", title="Aaa", menu=MENU_EFFECTS, category="Edges")
    assert _submenu(MENU_EFFECTS, "Edges") == (
        "bleed_edges",
        "drop_shadow",
        "edge_detection",
        "feather",
        "glow",
        "morphology",
        "outline",
        "aaa",
    )


def test_menu_layout_merges_labels_ignoring_case_and_keeps_the_first_spelling(
    register_addon_operation,
):
    register_addon_operation(name="lower_edges", menu=MENU_EFFECTS, category="edges")
    register_addon_operation(name="upper_edges", menu=MENU_EFFECTS, category="  EDGES ")
    labels = _labels(MENU_EFFECTS)
    assert labels.count("Edges") == 1
    assert [label for label in labels if label.casefold() == "edges"] == ["Edges"]
    assert _submenu(MENU_EFFECTS, "Edges")[-2:] == ("lower_edges", "upper_edges")


def test_menu_layout_keeps_the_first_addon_spelling_of_a_new_label(register_addon_operation):
    register_addon_operation(name="first", menu=MENU_EFFECTS, category="Zzz Addon")
    register_addon_operation(name="second", menu=MENU_EFFECTS, category="zzz ADDON")
    assert _labels(MENU_EFFECTS)[-1] == "Zzz Addon"
    assert _submenu(MENU_EFFECTS, "Zzz Addon") == ("first", "second")


def test_menu_layout_puts_uncategorised_operations_at_top_level(register_addon_operation):
    from daubed.ops import menu_layout

    register_addon_operation(name="bare", menu=MENU_EFFECTS)
    register_addon_operation(name="blank", menu=MENU_EFFECTS, category="   ")
    submenus, top_level = menu_layout(MENU_EFFECTS)
    assert top_level == ("bare", "blank")
    assert all("bare" not in names and "blank" not in names for _label, names in submenus)


def test_menu_layout_only_answers_for_the_menu_asked_about(register_addon_operation):
    from daubed.ops import menu_layout

    register_addon_operation(name="adj", menu=MENU_ADJUSTMENTS, category="Edges")
    effects_submenus, effects_top = menu_layout(MENU_EFFECTS)
    assert all("adj" not in names for _label, names in effects_submenus)
    assert "adj" not in effects_top
    assert _submenu(MENU_ADJUSTMENTS, "Edges") == ("adj",)


# ----------------------------------------------------------------------
# Invert: availability
# ----------------------------------------------------------------------


def test_invert_is_available_on_an_indexed_document_with_no_selection():
    op = InvertOperation()
    assert op.availability(indexed_doc()).enabled is True


def test_invert_refuses_on_an_indexed_document_with_a_selection():
    doc = indexed_doc()
    doc.selection = Selection.from_rect(Rect(0, 0, 2, 2))
    availability = InvertOperation().availability(doc)
    assert availability.enabled is False
    assert availability.reason  # names why, per A1's settled greying


def test_invert_is_available_on_a_truecolour_document_with_a_selection():
    """The refusal is indexed-specific: a truecolour selection narrows the
    edit instead of being incompatible with it."""
    doc = rgba_doc()
    doc.selection = Selection.from_rect(Rect(0, 0, 2, 2))
    assert InvertOperation().availability(doc).enabled is True


def test_invert_at_fifty_percent_coverage_lands_at_the_midpoint():
    """A feathered selection blends the inverted colour through its coverage,
    and one undo restores exactly. Revert: keep the `to_mask` gather in
    `ops/palette_space.py` when coverage is present."""
    doc_full = opaque_rgba_doc(w=16, h=12)
    before = doc_full.layers[0].pixels.copy()
    InvertOperation().apply(doc_full, {})
    full = doc_full.layers[0].pixels.copy()

    doc = opaque_rgba_doc(w=16, h=12)
    selection = half_feathered_selection(Rect(3, 2, 10, 8))
    doc.selection = selection
    assert InvertOperation().apply(doc, {}) is True
    assert_blended_through(doc.layers[0].pixels, before, full, selection)

    doc.history.undo(doc)
    np.testing.assert_array_equal(doc.layers[0].pixels, before)


# ----------------------------------------------------------------------
# Invert: Control 1 - preserves len(palette), trns_length and alpha
# ----------------------------------------------------------------------


def test_invert_preserves_the_palette_shape_and_negates_only_rgb():
    doc = indexed_doc()
    before = doc.palette
    changed = InvertOperation().apply(doc, {})
    assert changed is True

    after = doc.palette
    assert len(after) == len(before)
    assert after.trns_length == before.trns_length
    np.testing.assert_array_equal(after.entries[:, 3], before.entries[:, 3])
    expected_rgb = (255 - before.entries[:, :3].astype(np.int16)).astype(np.uint8)
    np.testing.assert_array_equal(after.entries[:, :3], expected_rgb)


def test_invert_touches_no_pixel_index():
    """Indices are untouched: only the palette moves."""
    doc = indexed_doc()
    pixels_before = doc.layers[0].pixels.copy()
    InvertOperation().apply(doc, {})
    np.testing.assert_array_equal(doc.layers[0].pixels, pixels_before)


# ----------------------------------------------------------------------
# Invert: Control 2 - one history item, a byte-identical undo, no-op is unrecorded
# ----------------------------------------------------------------------


def test_invert_records_exactly_one_parametric_item():
    doc = indexed_doc()
    InvertOperation().apply(doc, {})
    items = doc.history.undo_items()
    assert len(items) == 1
    # The kind matters, not merely the count: a snapshot-based implementation
    # would also produce one item that round-trips.
    assert isinstance(items[0], ParametricItem)
    assert items[0].field == "palette"


def test_invert_undo_restores_the_same_palette_object_bypassing_the_command():
    """Reverted by writing `document.palette` directly rather than through
    `commands.set_palette` again: this must go red while `test_history.py`
    stays green."""
    doc = indexed_doc()
    original = doc.palette
    InvertOperation().apply(doc, {})
    inverted = doc.palette
    assert inverted is not original

    doc.history.undo(doc)
    assert doc.palette is original

    doc.history.redo(doc)
    assert doc.palette is inverted


# ----------------------------------------------------------------------
# Brightness/Contrast
# ----------------------------------------------------------------------


def test_brightness_contrast_zero_and_zero_changes_nothing_and_records_nothing():
    doc = indexed_doc()
    before = doc.palette
    changed = BrightnessContrastOperation().apply(doc, {"brightness": 0, "contrast": 0})
    assert changed is False
    assert doc.palette is before
    assert doc.history.undo_items() == ()


def test_brightness_contrast_missing_values_default_to_the_schema_default():
    """`apply` is driven by a literal dict, and a caller that omits a key
    gets the option's own default rather than a `KeyError`."""
    doc = indexed_doc()
    changed = BrightnessContrastOperation().apply(doc, {})
    assert changed is False


def test_brightness_contrast_preserves_the_palette_shape():
    doc = indexed_doc()
    before = doc.palette
    changed = BrightnessContrastOperation().apply(
        doc, {"brightness": 20, "contrast": -30}
    )
    assert changed is True
    after = doc.palette
    assert len(after) == len(before)
    assert after.trns_length == before.trns_length
    np.testing.assert_array_equal(after.entries[:, 3], before.entries[:, 3])


def test_brightness_contrast_records_exactly_one_parametric_item():
    doc = indexed_doc()
    BrightnessContrastOperation().apply(doc, {"brightness": 10, "contrast": 10})
    items = doc.history.undo_items()
    assert len(items) == 1
    assert isinstance(items[0], ParametricItem)


def test_brightness_contrast_on_truecolour_records_a_snapshot():
    doc = rgba_doc()
    before_pixels = doc.layers[0].pixels.copy()
    changed = BrightnessContrastOperation().apply(
        doc, {"brightness": -15, "contrast": 40}
    )
    assert changed is True
    items = doc.history.undo_items()
    assert len(items) == 1
    assert isinstance(items[0], SnapshotItem)
    expected_rgb = adjust(before_pixels[:, :, :3], -15, 40)
    np.testing.assert_array_equal(doc.layers[0].pixels[:, :, :3], expected_rgb)
    # Alpha untouched.
    np.testing.assert_array_equal(doc.layers[0].pixels[:, :, 3], before_pixels[:, :, 3])


def test_brightness_contrast_on_truecolour_honours_the_selection():
    doc = rgba_doc(w=6, h=4)
    doc.selection = Selection.from_rect(Rect(0, 0, 2, 2))
    before = doc.layers[0].pixels.copy()
    BrightnessContrastOperation().apply(doc, {"brightness": 50, "contrast": 0})
    after = doc.layers[0].pixels

    expected_inside = adjust(before[0:2, 0:2, :3], 50, 0)
    np.testing.assert_array_equal(after[0:2, 0:2, :3], expected_inside)
    # Outside the selection: untouched.
    np.testing.assert_array_equal(after[2:, :, :3], before[2:, :, :3])
    np.testing.assert_array_equal(after[:, :, 3], before[:, :, 3])


# ----------------------------------------------------------------------
# Brightness/Contrast: Control 3 - numpy reference cross-check
# ----------------------------------------------------------------------


def _reference_adjust(rgb: np.ndarray, brightness: int, contrast: int) -> np.ndarray:
    """Structurally different from `adjust`: an explicit per-element loop
    using `math.floor(x + 0.5)`, not a vectorised copy of the same
    expression. If this cannot be made to disagree with `adjust` by
    reverting to truncation, the control proves nothing: it would be
    computing the implementation's own answer twice."""
    factor = 1.0 + contrast / 100.0
    out = np.empty_like(rgb)
    flat_in = rgb.reshape(-1)
    flat_out = out.reshape(-1)
    for i in range(flat_in.size):
        value = (float(flat_in[i]) - 128.0) * factor + 128.0 + brightness
        rounded = math.floor(value + 0.5)
        flat_out[i] = max(0, min(255, rounded))
    return out


#: At least one value lands exactly on a half-integer, which is the one place
#: numpy's round-half-to-even and this program's pinned round-half-up
#: disagree. brightness=0, contrast=50 gives factor 1.5; an input channel of
#: 127 maps to (127-128)*1.5+128 = 126.5 exactly.
HALF_INTEGER_CASES = [
    (0, 50, np.array([[127, 0, 255]], dtype=np.uint8)),
    (7, -20, np.array([[10, 200, 128]], dtype=np.uint8)),
    (-33, 80, np.array([[0, 64, 255]], dtype=np.uint8)),
    # The far ends of both ranges: brightness -255 and contrast 400.
    (-255, 400, np.array([[77, 128, 200]], dtype=np.uint8)),
    (255, -100, np.array([[0, 128, 255]], dtype=np.uint8)),
]


@pytest.mark.parametrize("brightness,contrast,rgb", HALF_INTEGER_CASES)
def test_adjust_matches_the_independent_reference(brightness, contrast, rgb):
    fast = adjust(rgb, brightness, contrast)
    reference = _reference_adjust(rgb, brightness, contrast)
    np.testing.assert_array_equal(fast, reference)


def test_a_half_integer_case_actually_lands_on_x_half():
    """Without this, `HALF_INTEGER_CASES` could all be a fixture-shaped
    accident rather than proof the case the control needs is present."""
    brightness, contrast, rgb = HALF_INTEGER_CASES[0]
    factor = 1.0 + contrast / 100.0
    value = (float(rgb[0, 0]) - 128.0) * factor + 128.0 + brightness
    assert value == int(value) + 0.5


# ----------------------------------------------------------------------
# Brightness/Contrast: schema declares a slider and a gradient on both knobs
# ----------------------------------------------------------------------


def test_brightness_contrast_declares_a_gradient_on_both_knobs():
    """Asserted on the schema, not the widget: `OperationDialog` only reads
    `option.slider`/`option.gradient` to decide what to render, so this is
    the fact that decides the dialog's behaviour, independent of any Qt
    plumbing on top of it."""
    schema = {option.name: option for option in BrightnessContrastOperation().options_schema()}
    assert schema["brightness"].slider is True
    assert schema["brightness"].gradient == "brightness-delta"
    assert schema["contrast"].slider is True
    assert schema["contrast"].gradient == "contrast-delta"


# ----------------------------------------------------------------------
# Brightness/Contrast: the Shift together method
# ----------------------------------------------------------------------


def test_brightness_contrast_method_comes_first_and_defaults_to_per_channel():
    """A missing or unknown stored Method clamps to Per channel, so a macro,
    script or settings file written before the option keeps its meaning."""
    schema = BrightnessContrastOperation().options_schema()
    method = schema[0]
    assert method.name == "method"
    assert method.default == METHOD_PER_CHANNEL
    assert [value for value, _label in method.choices] == [
        METHOD_PER_CHANNEL,
        METHOD_TOGETHER,
    ]
    assert method.clamp("bogus") == METHOD_PER_CHANNEL


def test_shift_together_keeps_the_gaps_between_an_unclipped_colours_channels():
    """Control: route `together` to the per-channel branch; this goes red."""
    rgb = np.array([[150, 110, 90]], dtype=np.uint8)
    out = adjust(rgb, 0, 50, method=METHOD_TOGETHER).astype(int)
    assert out[0, 0] - out[0, 1] == 150 - 110
    assert out[0, 1] - out[0, 2] == 110 - 90
    assert out[0, 0] != 150


def test_shift_together_gives_every_unclipped_channel_one_shift_at_every_setting():
    """A .5 tie (`(135, 91, 37)` at contrast -95 has luma exactly 98) used to
    round the channels apart through float noise. Control: drop the median
    step; this goes red at hundreds of settings."""
    tie = np.array([[135, 91, 37]], dtype=np.uint8)
    assert adjust(tie, 0, -95, method=METHOD_TOGETHER).tolist() == [[164, 120, 66]]
    # Every 15th level: 255 settings fail without the fix, in under a second.
    cube = _sampled_cube(step=15)
    values = cube.astype(int)
    broken = []
    for brightness in (-37, 0, 50):
        for contrast in range(CONTRAST_RANGE[0], CONTRAST_RANGE[1] + 1):
            shift = adjust(cube, brightness, contrast, method=METHOD_TOGETHER).astype(int) - values
            unclipped = np.all((values + shift > 0) & (values + shift < 255), axis=-1)
            if np.any(np.ptp(shift[unclipped], axis=-1) != 0):
                broken.append((brightness, contrast))
    assert broken == []


def _paint_net_brightness_contrast(rgb: np.ndarray, brightness: int, contrast: int) -> np.ndarray:
    """Paint.NET 3's integer formula, following Pinta's
    `BrightnessContrastPixelOp`: one shift per pixel from its integer
    intensity, with truncating division. Pinta took it from Paint.NET 3;
    both are MIT-licensed, and the code carries these notices:

        Copyright (C) 2007 Rick Brewster, Chris Crosetto, Tom Jackson, Michael
        Kelsey, Brandon Ortiz, Craig Taylor, Chris Trevino, and Luke Walker.
        Portions Copyright (C) 2007 Microsoft Corporation. All Rights Reserved.
        Copyright (c) 2010 Jonathan Pobst

        Permission is hereby granted, free of charge, to any person obtaining a
        copy of this software and associated documentation files (the
        "Software"), to deal in the Software without restriction, including
        without limitation the rights to use, copy, modify, merge, publish,
        distribute, sublicense, and/or sell copies of the Software, and to permit
        persons to whom the Software is furnished to do so, subject to the
        following conditions:

        The above copyright notice and this permission notice shall be included
        in all copies or substantial portions of the Software.

        THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS
        OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
        MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN
        NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM,
        DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
        OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE
        USE OR OTHER DEALINGS IN THE SOFTWARE.
    """
    values = rgb.astype(np.int64)
    intensity = (7471 * values[:, 2] + 38470 * values[:, 1] + 19595 * values[:, 0]) >> 16
    if contrast < 0:
        multiply, divide = contrast + 100, 100
    else:
        multiply, divide = 100, 100 - contrast

    def trunc_div(numerator):
        return np.sign(numerator) * (np.abs(numerator) // divide)

    if contrast < 0:
        shift = trunc_div((intensity - 127) * multiply) + 127 - intensity + brightness
    else:
        shift = trunc_div((intensity - 127 + brightness) * multiply) + 127 - intensity
    return np.clip(values + shift[:, np.newaxis], 0, 255)


def _sampled_cube(step: int = 3) -> np.ndarray:
    levels = np.arange(0, 256, step)
    r, g, b = np.meshgrid(levels, levels, levels, indexing="ij")
    return np.stack([r.ravel(), g.ravel(), b.ravel()], axis=-1).astype(np.uint8)


@pytest.mark.parametrize(
    "reference,ours",
    [((0, -50), (0, -50)), ((0, 25), (0, 33))],
    ids=["contrast_-50", "contrast_25"],
)
def test_shift_together_matches_the_reference_formula_within_one_level(reference, ours):
    """Paint.NET's contrast c is daubED's factor (c+100)/100 below 0 and
    100/(100-c) above. Control: run `per_channel` instead; 65 and 90 off."""
    cube = _sampled_cube()
    expected = _paint_net_brightness_contrast(cube, *reference)
    got = adjust(cube, *ours, method=METHOD_TOGETHER).astype(np.int64)
    assert np.abs(got - expected).max() <= 1


def test_a_grey_comes_out_bitwise_the_same_under_both_methods():
    """Every grey, every contrast, several brightnesses. The contrast and
    brightness bars sweep a grey through `adjust` with no method, so this is
    also what keeps them right under Shift together. Control: the plain
    `v + (Y - 128)(f - 1) + b` form goes red on the .5 ties."""
    greys = np.repeat(np.arange(256, dtype=np.uint8)[:, np.newaxis], 3, axis=1)
    mismatches = []
    for brightness in (-255, -100, -37, 0, 1, 50, 255):
        for contrast in range(CONTRAST_RANGE[0], CONTRAST_RANGE[1] + 1):
            per_channel = adjust(greys, brightness, contrast)
            together = adjust(greys, brightness, contrast, method=METHOD_TOGETHER)
            if not np.array_equal(per_channel, together):
                mismatches.append((brightness, contrast))
    assert mismatches == []


def test_contrast_zero_gives_the_same_result_under_both_methods():
    cube = _sampled_cube()
    for brightness in (-200, -7, 0, 33, 255):
        np.testing.assert_array_equal(
            adjust(cube, brightness, 0),
            adjust(cube, brightness, 0, method=METHOD_TOGETHER),
        )


def test_a_macro_step_without_a_method_runs_per_channel():
    """Each replayed step gets a fresh instance resolved from the schema, so
    a step recorded before Method existed still runs Per channel."""
    document = rgba_doc()
    before = document.layers[0].pixels[:, :, :3].copy()
    macro = Macro(
        "m", "M", (MacroStep("brightness_contrast", {"brightness": 20, "contrast": 50}),)
    )
    assert replay(macro, document).completed
    np.testing.assert_array_equal(
        document.layers[0].pixels[:, :, :3], adjust(before, 20, 50, METHOD_PER_CHANNEL)
    )
    assert not np.array_equal(
        adjust(before, 20, 50, METHOD_PER_CHANNEL), adjust(before, 20, 50, METHOD_TOGETHER)
    )


@pytest.mark.parametrize("method", [METHOD_PER_CHANNEL, METHOD_TOGETHER])
def test_brightness_contrast_runs_the_chosen_method_on_the_palette(method):
    doc = indexed_doc()
    before = doc.palette
    changed = BrightnessContrastOperation().apply(
        doc, {"method": method, "brightness": 20, "contrast": 60}
    )
    assert changed is True
    after = doc.palette
    assert len(after) == len(before)
    assert after.trns_length == before.trns_length
    np.testing.assert_array_equal(after.entries[:, 3], before.entries[:, 3])
    np.testing.assert_array_equal(
        after.entries[:, :3], adjust(before.entries[:, :3], 20, 60, method)
    )


def test_invert_matches_a_hand_written_negation():
    rgb = np.array([[0, 128, 255], [1, 254, 127]], dtype=np.uint8)
    expected = np.array([[255, 127, 0], [254, 1, 128]], dtype=np.uint8)
    np.testing.assert_array_equal(invert(rgb), expected)


# ----------------------------------------------------------------------
# Hue/Saturation: availability (the one Adjustment that keeps the refusal
# for the reason it really applies: this rewrites the whole palette)
# ----------------------------------------------------------------------


def test_hue_saturation_is_available_on_an_indexed_document_with_no_selection():
    op = HueSaturationOperation()
    assert op.availability(indexed_doc()).enabled is True


def test_hue_saturation_refuses_on_an_indexed_document_with_a_selection():
    doc = indexed_doc()
    doc.selection = Selection.from_rect(Rect(0, 0, 2, 2))
    availability = HueSaturationOperation().availability(doc)
    assert availability.enabled is False
    assert availability.reason  # names why, per A1's settled greying


def test_hue_saturation_is_available_on_a_truecolour_document_with_a_selection():
    doc = rgba_doc()
    doc.selection = Selection.from_rect(Rect(0, 0, 2, 2))
    assert HueSaturationOperation().availability(doc).enabled is True


# ----------------------------------------------------------------------
# Hue/Saturation: preserves the palette's shape, alpha and indices
# ----------------------------------------------------------------------


def test_hue_saturation_preserves_the_palette_shape_and_shifts_only_rgb():
    doc = indexed_doc()
    before = doc.palette
    changed = HueSaturationOperation().apply(
        doc, {"hue": 90, "saturation": 20, "lightness": -10}
    )
    assert changed is True

    after = doc.palette
    assert len(after) == len(before)
    assert after.trns_length == before.trns_length
    np.testing.assert_array_equal(after.entries[:, 3], before.entries[:, 3])


def test_hue_saturation_touches_no_pixel_index():
    doc = indexed_doc()
    pixels_before = doc.layers[0].pixels.copy()
    HueSaturationOperation().apply(doc, {"hue": 45, "saturation": 0, "lightness": 0})
    np.testing.assert_array_equal(doc.layers[0].pixels, pixels_before)


def test_hue_saturation_zero_zero_zero_changes_nothing_and_records_nothing():
    doc = indexed_doc()
    before = doc.palette
    changed = HueSaturationOperation().apply(
        doc, {"hue": 0, "saturation": 0, "lightness": 0}
    )
    assert changed is False
    assert doc.palette is before
    assert doc.history.undo_items() == ()


def test_hue_saturation_missing_values_default_to_the_schema_default():
    doc = indexed_doc()
    changed = HueSaturationOperation().apply(doc, {})
    assert changed is False


def test_hue_saturation_records_exactly_one_parametric_item():
    doc = indexed_doc()
    HueSaturationOperation().apply(
        doc, {"hue": 30, "saturation": 0, "lightness": 0}
    )
    items = doc.history.undo_items()
    assert len(items) == 1
    assert isinstance(items[0], ParametricItem)
    assert items[0].field == "palette"


def test_hue_saturation_on_truecolour_records_a_snapshot():
    doc = rgba_doc()
    before_pixels = doc.layers[0].pixels.copy()
    changed = HueSaturationOperation().apply(
        doc, {"hue": -60, "saturation": 40, "lightness": 10}
    )
    assert changed is True
    items = doc.history.undo_items()
    assert len(items) == 1
    assert isinstance(items[0], SnapshotItem)
    expected_rgb = hue_saturation_adjust(
        before_pixels[:, :, :3], -60, 40, 10
    )
    np.testing.assert_array_equal(doc.layers[0].pixels[:, :, :3], expected_rgb)
    # Alpha untouched.
    np.testing.assert_array_equal(doc.layers[0].pixels[:, :, 3], before_pixels[:, :, 3])


def test_hue_saturation_on_truecolour_honours_the_selection():
    doc = rgba_doc(w=6, h=4)
    doc.selection = Selection.from_rect(Rect(0, 0, 2, 2))
    before = doc.layers[0].pixels.copy()
    HueSaturationOperation().apply(
        doc, {"hue": 120, "saturation": 0, "lightness": 0}
    )
    after = doc.layers[0].pixels

    expected_inside = hue_saturation_adjust(before[0:2, 0:2, :3], 120, 0, 0)
    np.testing.assert_array_equal(after[0:2, 0:2, :3], expected_inside)
    # Outside the selection: untouched.
    np.testing.assert_array_equal(after[2:, :, :3], before[2:, :, :3])
    np.testing.assert_array_equal(after[:, :, 3], before[:, :, 3])


# ----------------------------------------------------------------------
# Hue/Saturation: schema declares a slider and a gradient on all four knobs
# ----------------------------------------------------------------------


def test_hue_saturation_declares_a_gradient_on_all_four_knobs():
    """Asserted on the schema, not the widget: see the same-shaped
    Brightness/Contrast control above for why the schema fact is what
    matters here, not the rendered field."""
    schema = {option.name: option for option in HueSaturationOperation().options_schema()}
    assert schema["hue"].slider is True
    assert schema["hue"].gradient == "hue-delta"
    assert schema["saturation"].slider is True
    assert schema["saturation"].gradient == "saturation-delta"
    assert schema["lightness"].slider is True
    assert schema["lightness"].gradient == "lightness-delta"
    assert schema["midtones"].slider is True
    assert schema["midtones"].gradient == "midtones-delta"
    assert (schema["midtones"].minimum, schema["midtones"].maximum, schema["midtones"].default) == (
        -100, 100, 0
    )


# ----------------------------------------------------------------------
# Hue/Saturation: per-hue-range mode
# ----------------------------------------------------------------------

DELTA_KNOBS = ("hue", "saturation", "lightness", "midtones")
BOUNDS_KNOBS = ("core_start", "core_end", "falloff_left", "falloff_right")
BOUNDS_NAMES = frozenset(option_name(r, k) for r in RANGE_NAMES for k in BOUNDS_KNOBS)
BAND_KNOBS = ("low", "high", "falloff_low", "falloff_high")
BAND_OPTION_NAMES = [f"{b}_{k}" for b in ("saturation", "lightness") for k in BAND_KNOBS]
BAND_NAMES = frozenset(f"{r}_{n}" for r in RANGE_NAMES for n in BAND_OPTION_NAMES)
HUE_SATURATION_SCHEMA = {o.name: o for o in HueSaturationOperation().options_schema()}

#: Each default range's core centre, written out rather than read from the
#: core so a mis-wired range cannot agree with itself.
RANGE_CENTRES = {
    "reds": 0, "yellows": 60, "greens": 120, "cyans": 180, "blues": 240, "magentas": 300
}


def _rgba_document(rgb: np.ndarray) -> Document:
    h, w = rgb.shape[:2]
    pixels = np.full((h, w, 4), 255, dtype=np.uint8)
    pixels[:, :, :3] = rgb
    pixels[:, :, 3] = (np.arange(h * w).reshape(h, w) * 7 % 256).astype(np.uint8)
    return Document(size=Size(w, h), kind=PixelKind.RGBA8, layers=[Layer(pixels=pixels, name="L0")])


def _hue_wheel() -> np.ndarray:
    """Thirty-six fully saturated colours at L 0.5, one per 10 degrees, as 6x6."""
    rows = [colorsys.hls_to_rgb(h / 360.0, 0.5, 1.0) for h in range(0, 360, 10)]
    wheel = np.array([[round(c * 255) for c in rgb] for rgb in rows], dtype=np.uint8)
    return wheel.reshape(6, 6, 3)


def _grid_document() -> Document:
    """Every colour on a 15-level step per channel (18**3 = 72 x 81)."""
    levels = np.arange(0, 256, 15, dtype=np.uint8)
    r, g, b = np.meshgrid(levels, levels, levels, indexing="ij")
    return _rgba_document(np.stack([r, g, b], axis=-1).reshape(81, 72, 3))


#: Output of the Master-only operation: `(values, rgba_doc RGB, indexed_doc
#: palette, grid RGB sha256)`. The hue golden was captured before the range
#: mode existed and still holds, so an old hue macro replays to the pixels it
#: made then. The other two were regenerated when Saturation and Lightness
#: moved to the Perceptual method's scale: stored values keep their numbers
#: and apply at the new strength, since no conversion between the two
#: formulas is exact.
PRE_RANGE_GOLDENS = [
    (
        {"hue": 37},
        [[248, 230, 190], [155, 207, 26], [245, 21, 115], [91, 239, 45], [5, 62, 159],
         [172, 54, 236], [199, 46, 195], [189, 32, 205], [114, 7, 134], [222, 70, 57],
         [8, 149, 101], [10, 22, 12], [31, 208, 24], [41, 7, 37], [11, 65, 85],
         [104, 225, 185], [117, 226, 8], [159, 107, 26], [124, 163, 33], [41, 201, 166],
         [71, 70, 228], [116, 40, 179], [0, 108, 177], [171, 13, 188]],
        [[12, 10, 30, 255], [42, 40, 60, 64], [72, 70, 90, 128], [102, 100, 120, 192],
         [0, 0, 0, 0], [132, 130, 150, 255], [162, 160, 180, 255], [192, 190, 210, 255]],
        "c6b4a3ccc7e27a1226f1f5d215d5ded87be693123b61b07b88d2b4fe3d8a57f3",
    ),
    (
        {"saturation": -40, "lightness": 15},
        [[236, 208, 206], [195, 165, 103], [197, 87, 201], [217, 231, 132], [79, 156, 157],
         [95, 92, 185], [122, 90, 168], [103, 77, 165], [67, 52, 117], [191, 107, 152],
         [73, 145, 76], [52, 56, 50], [169, 201, 108], [56, 47, 65], [64, 102, 89],
         [151, 213, 154], [217, 204, 106], [142, 74, 74], [164, 143, 97], [106, 188, 119],
         [123, 172, 204], [80, 85, 151], [79, 169, 149], [87, 61, 150]],
        [[50, 55, 60, 255], [75, 80, 85, 64], [101, 106, 111, 128], [126, 131, 136, 192],
         [38, 38, 38, 0], [152, 157, 162, 255], [177, 182, 187, 255], [203, 208, 213, 255]],
        "59842c588c095841cd75e9cc4faf36450ec1732f4b3ad70c93e7e5ee777a50e1",
    ),
    (
        {"hue": -120, "saturation": 60, "lightness": -20},
        [[133, 124, 204], [112, 0, 204], [0, 204, 204], [204, 0, 172], [191, 195, 0],
         [11, 204, 24], [0, 204, 126], [0, 204, 88], [0, 204, 37], [0, 159, 204],
         [202, 0, 0], [23, 0, 7], [204, 0, 81], [0, 69, 31], [104, 46, 0],
         [204, 0, 0], [182, 0, 204], [0, 0, 204], [95, 0, 186], [204, 0, 0],
         [164, 204, 0], [23, 204, 1], [204, 135, 0], [0, 204, 72]],
        [[19, 41, 0, 255], [43, 65, 20, 64], [67, 89, 44, 128], [91, 113, 68, 192],
         [0, 0, 0, 0], [115, 137, 92, 255], [139, 161, 116, 255], [163, 185, 140, 255]],
        "2e425fe82d2a67040e301bb48276861989f7bc1347514284e70380e122f1d54b",
    ),
]


@pytest.mark.parametrize(
    "values,rgb,palette,grid_digest", PRE_RANGE_GOLDENS, ids=["hue", "sat_light", "all_three"]
)
def test_a_pre_range_macro_replays_to_the_pixels_it_made_before(values, rgb, palette, grid_digest):
    """Through `replay`, which defaults every range key such a step never
    carried, and Method, which such a step never carried either, to
    Perceptual. Revert: give a range delta a non-zero default, or make HSL
    the default method; this goes red."""
    macro = Macro("m", "M", (MacroStep("hue_saturation", values),))
    truecolour, indexed, grid = rgba_doc(), indexed_doc(), _grid_document()
    for document in (truecolour, indexed, grid):
        assert replay(macro, document).completed
    assert truecolour.layers[0].pixels[:, :, :3].reshape(-1, 3).tolist() == rgb
    assert indexed.palette.entries.tolist() == palette
    digest = hashlib.sha256(grid.layers[0].pixels[:, :, :3].tobytes()).hexdigest()
    assert digest == grid_digest


def test_hue_saturation_declares_method_master_then_sixteen_flat_options_per_range():
    schema = HueSaturationOperation().options_schema()
    assert len(schema) == 101
    assert schema[0].default == "perceptual"
    assert [value for value, _label in schema[0].choices] == ["perceptual", "hsl"]
    assert [o.name for o in schema] == ["method", *DELTA_KNOBS] + [
        f"{r}_{k}"
        for r in RANGE_NAMES
        for k in DELTA_KNOBS + BOUNDS_KNOBS + tuple(BAND_OPTION_NAMES)
    ]
    master = {k: HUE_SATURATION_SCHEMA[k] for k in DELTA_KNOBS}
    for range_name in RANGE_NAMES:
        for knob in DELTA_KNOBS:
            option = HUE_SATURATION_SCHEMA[option_name(range_name, knob)]
            expected = master[knob]
            assert (option.minimum, option.maximum, option.default) == (
                expected.minimum, expected.maximum, 0
            )
            assert option.slider and option.gradient == expected.gradient
        for knob, maximum in zip(BOUNDS_KNOBS, (359, 359, 180, 180)):
            option = HUE_SATURATION_SCHEMA[option_name(range_name, knob)]
            assert (option.minimum, option.maximum) == (0, maximum)
        for knob, default in zip(BAND_OPTION_NAMES, (0, 100, 0, 0) * 2):
            option = HUE_SATURATION_SCHEMA[f"{range_name}_{knob}"]
            assert (option.minimum, option.maximum, option.default) == (0, 100, default)
            assert "band" in option.label


def test_hue_saturation_range_bounds_default_to_photoshops():
    """Written out, not read from the core's table, so a typo there shows."""
    defaults = {
        name: tuple(HUE_SATURATION_SCHEMA[option_name(name, k)].default for k in BOUNDS_KNOBS)
        for name in RANGE_NAMES
    }
    assert defaults == {
        "reds": (345, 15, 30, 30),
        "yellows": (45, 75, 30, 30),
        "greens": (105, 135, 30, 30),
        "cyans": (165, 195, 30, 30),
        "blues": (225, 255, 30, 30),
        "magentas": (285, 315, 30, 30),
    }


def test_hue_saturation_all_defaults_are_the_identity():
    values = {name: option.default for name, option in HUE_SATURATION_SCHEMA.items()}
    assert HueSaturationOperation().preview_transform(values, None) is unchanged


@pytest.mark.parametrize("name", list(HUE_SATURATION_SCHEMA))
def test_every_delta_knob_alone_is_an_edit_and_no_bounds_knob_alone_is(name):
    """Over all 101 options. A bounds or band knob only says where a delta
    lands, and Method only how one is measured, so on its own none may record
    anything, however far it moves."""
    option = HUE_SATURATION_SCHEMA[name]
    operation = HueSaturationOperation()
    document = _rgba_document(_hue_wheel())
    before = document.layers[0].pixels.copy()
    if name in BOUNDS_NAMES or name in BAND_NAMES or name == "method":
        if name == "method":
            value = "hsl"
        else:
            value = option.maximum if option.default != option.maximum else option.minimum
        assert operation.preview_transform({name: value}, document) is unchanged
        assert operation.apply(document, {name: value}) is False
        assert document.history.undo_items() == ()
        np.testing.assert_array_equal(document.layers[0].pixels, before)
    else:
        assert operation.apply(document, {name: option.minimum}) is True
        assert not np.array_equal(document.layers[0].pixels, before)


def test_a_range_edit_alone_recolours_that_range_and_nothing_else():
    """The range path end to end, Master at 0/0/0. Revert: have
    `preview_transform` ignore range deltas; this goes red."""
    rgb = np.array([[[255, 0, 0], [0, 0, 255], [128, 128, 128], [0, 255, 0]]], dtype=np.uint8)
    document = _rgba_document(rgb)
    before = document.layers[0].pixels.copy()

    assert HueSaturationOperation().apply(document, {"reds_hue": 60}) is True

    after = document.layers[0].pixels
    assert after[0, :, :3].tolist() == [[255, 255, 0], [0, 0, 255], [128, 128, 128], [0, 255, 0]]
    expected = hsl_shift_ranges_rgb(
        before[:, :, :3], ranges=(HueRangeEdit(DEFAULT_RANGE_BOUNDS["reds"], hue=60),)
    )
    np.testing.assert_array_equal(after[:, :, :3], expected)
    np.testing.assert_array_equal(after[:, :, 3], before[:, :, 3])
    items = document.history.undo_items()
    assert len(items) == 1 and isinstance(items[0], SnapshotItem)


@pytest.mark.parametrize("range_name", RANGE_NAMES)
def test_each_ranges_delta_lands_on_that_ranges_hues(range_name):
    """Desaturating one range at its default bounds greys its core, touches
    its falloff, and leaves every hue 45 or more degrees from its centre."""
    wheel = _hue_wheel()
    document = _rgba_document(wheel)
    HueSaturationOperation().apply(document, {option_name(range_name, "saturation"): -100})
    after = document.layers[0].pixels[:, :, :3].reshape(-1, 3)
    centre = RANGE_CENTRES[range_name]
    for index, (hue, original) in enumerate(zip(range(0, 360, 10), wheel.reshape(-1, 3))):
        distance = min((hue - centre) % 360, (centre - hue) % 360)
        pixel = after[index].tolist()
        if distance >= 45:
            assert pixel == original.tolist(), hue
        elif distance < 15:
            assert pixel[0] == pixel[1] == pixel[2], hue
        else:
            assert pixel != original.tolist(), hue


def test_a_ranges_bounds_options_move_where_its_delta_lands():
    """Reds retargeted to a core of 105..135 with a right falloff only, edges
    off the wheel's 10-degree steps. Revert: build every range's bounds from
    the defaults; this goes red."""
    wheel = _hue_wheel()
    document = _rgba_document(wheel)
    HueSaturationOperation().apply(
        document,
        {
            "reds_saturation": -100,
            "reds_core_start": 105,
            "reds_core_end": 135,
            "reds_falloff_left": 0,
            "reds_falloff_right": 40,
        },
    )
    after = document.layers[0].pixels[:, :, :3].reshape(-1, 3)
    moved = {
        hue
        for hue, a, b in zip(range(0, 360, 10), after, wheel.reshape(-1, 3))
        if not np.array_equal(a, b)
    }
    assert moved == {110, 120, 130, 140, 150, 160, 170}
    for hue in (110, 120, 130):
        pixel = after[hue // 10].tolist()
        assert pixel[0] == pixel[1] == pixel[2]


def test_the_range_values_are_the_ones_passed_not_the_defaults():
    """The transform `preview_transform` builds carries the requested bounds."""
    transform = HueSaturationOperation().preview_transform(
        {"blues_lightness": 10, "blues_core_start": 200, "blues_falloff_right": 5}, None
    )
    (edit,) = transform.keywords["ranges"]
    assert edit == HueRangeEdit(HueRangeBounds(200, 255, 30, 5), lightness=10)


def _saturated_indexed_doc() -> Document:
    """Saturated entries in several ranges, a grey, and the transparent index
    at 5 with `trns_length` neither 5+1 nor the palette length."""
    entries = np.array(
        [
            [0, 0, 255, 255],  # 0: blue
            [60, 60, 60, 128],  # 1: grey, partial
            [255, 0, 0, 255],  # 2: red
            [0, 200, 0, 64],  # 3: green, partial
            [200, 30, 30, 192],  # 4: red, partial
            [0, 0, 0, 0],  # 5: transparent
            [230, 20, 60, 255],  # 6: red leaning magenta
        ],
        dtype=np.uint8,
    )
    palette = Palette(entries=entries, trns_length=5)
    pixels = np.random.default_rng(11).integers(0, len(entries), size=(6, 8), dtype=np.uint8)
    return Document(
        size=Size(8, 6),
        kind=PixelKind.INDEX8,
        layers=[Layer(pixels=pixels, name="L0")],
        palette=palette,
    )


def test_a_range_edit_on_an_indexed_document_recolours_only_that_ranges_entries():
    document = _saturated_indexed_doc()
    before = document.palette
    pixels_before = document.layers[0].pixels.copy()

    changed = HueSaturationOperation().apply(document, {"reds_hue": 120, "reds_lightness": -10})

    assert changed is True
    after = document.palette
    assert document.kind is PixelKind.INDEX8
    np.testing.assert_array_equal(document.layers[0].pixels, pixels_before)
    assert len(after) == len(before) and after.trns_length == before.trns_length
    np.testing.assert_array_equal(after.entries[:, 3], before.entries[:, 3])
    for index in (0, 1, 3, 5):
        assert after.entries[index].tolist() == before.entries[index].tolist(), index
    for index in (2, 4, 6):
        assert after.entries[index].tolist() != before.entries[index].tolist(), index
    items = document.history.undo_items()
    assert len(items) == 1 and isinstance(items[0], ParametricItem)
    assert items[0].field == "palette"


def test_a_bounds_only_change_on_an_indexed_document_records_nothing():
    document = _saturated_indexed_doc()
    before = document.palette
    changed = HueSaturationOperation().apply(
        document, {"reds_core_start": 90, "greens_falloff_left": 0, "magentas_core_end": 10}
    )
    assert changed is False
    assert document.palette is before
    assert document.history.undo_items() == ()


# ----------------------------------------------------------------------
# Hue/Saturation: Control - the vectorised routine agrees with independent,
# structurally different per-pixel references: a bare `colorsys` rotation
# for hue (byte for byte), and `tests/hue_saturation_reference.py` for
# everything (within one level)
# ----------------------------------------------------------------------


def _scalar_rgb_to_hls(r: float, g: float, b: float) -> tuple[float, float, float]:
    """`colorsys.rgb_to_hls` written out, with the saturation denominator as
    `2.0 - sumc`. CPython 3.11.0 to 3.11.4 ship that form and every other
    release `2.0 - maxc - minc`, an ulp apart on some colours, which is
    enough to flip a byte at hues 15, 30 and 90. Calling the interpreter's
    own would make the reference depend on which Python runs the suite."""
    maxc, minc = max(r, g, b), min(r, g, b)
    sumc, rangec = maxc + minc, maxc - minc
    lightness_val = sumc / 2.0
    if minc == maxc:
        return 0.0, lightness_val, 0.0
    s = rangec / sumc if lightness_val <= 0.5 else rangec / (2.0 - sumc)
    rc, gc, bc = (maxc - r) / rangec, (maxc - g) / rangec, (maxc - b) / rangec
    if r == maxc:
        h = bc - gc
    elif g == maxc:
        h = 2.0 + rc - bc
    else:
        h = 4.0 + gc - rc
    return (h / 6.0) % 1.0, lightness_val, s


def _reference_hue_rotation(rgb: np.ndarray, hue: int) -> np.ndarray:
    """A scalar per-pixel loop through `colorsys`'s HLS conversion (the
    forward half written out above, the return half the standard library's
    own `hls_to_rgb`), independent of and structurally
    different from `hsl_shift_rgb`'s vectorised numpy formula: the
    algorithm `shifted_entries` used per entry before `hsl_shift_rgb` was
    extracted from it. Hue alone must still match it byte for byte under
    both methods, so an old hue-only macro replays to the pixels it made."""
    out = np.empty_like(rgb)
    flat_in = rgb.reshape(-1, 3)
    flat_out = out.reshape(-1, 3)
    for i in range(flat_in.shape[0]):
        red, green, blue = (int(v) / 255.0 for v in flat_in[i])
        h, lightness_val, s = _scalar_rgb_to_hls(red, green, blue)
        # colorsys reads s as 1 + 1ulp on e.g. (9, 14, 255); the old routine clipped it.
        lightness_val, s = min(1.0, max(0.0, lightness_val)), min(1.0, max(0.0, s))
        r2, g2, b2 = colorsys.hls_to_rgb((h + hue / 360.0) % 1.0, lightness_val, s)
        flat_out[i] = (
            min(255, max(0, round(r2 * 255))),
            min(255, max(0, round(g2 * 255))),
            min(255, max(0, round(b2 * 255))),
        )
    return out


def _step_17_cube() -> np.ndarray:
    """Every colour on a 17-level step per channel: 16**3 = 4096, as 64x64."""
    levels = np.arange(0, 256, 17, dtype=np.uint8)
    r, g, b = np.meshgrid(levels, levels, levels, indexing="ij")
    return np.stack([r, g, b], axis=-1).reshape(64, 64, 3)


@pytest.mark.parametrize("method", ["perceptual", "hsl"])
@pytest.mark.parametrize("hue", [15, 30, 90, 37, 180, -120])
def test_hue_alone_is_byte_identical_to_a_plain_colorsys_rotation(hue, method):
    """15, 30 and 90 are the hues where an inexact saturation step at
    factor 1 (`Y + (c - Y) * f` rather than `c * f + Y * (1 - f)`) lands a
    channel on the other side of a `.5` and flips its byte; without them
    this would pass having tested nothing. The blue-255 slice holds colours
    whose HLS saturation computes as 1 + 1ulp, such as (9, 14, 255), which
    move a level unless saturation is clipped before converting back."""
    cube = np.concatenate([_step_17_cube().reshape(-1, 3), _blue_255_slice()])
    expected = _reference_hue_rotation(cube, hue)
    np.testing.assert_array_equal(hsl_shift_rgb(cube, hue=hue, method=method), expected)
    np.testing.assert_array_equal(
        hsl_shift_ranges_rgb(cube, hue=hue, method=method), expected
    )


def _blue_255_slice() -> np.ndarray:
    """Every (r, g, 255) with r and g below 64: 4096 colours, many with HLS
    saturation reading just over 1."""
    r, g = np.meshgrid(np.arange(64), np.arange(64), indexing="ij")
    return np.stack([r, g, np.full_like(r, 255)], axis=-1).reshape(-1, 3).astype(np.uint8)


@pytest.mark.parametrize("hue", [15, 30, 90])
def test_hue_alone_gives_the_same_bytes_under_both_methods(hue):
    colours = _blue_255_slice()
    assert (np.array([[9, 14, 255]]) == colours).all(axis=1).any()
    np.testing.assert_array_equal(
        hsl_shift_rgb(colours, hue=hue, method="perceptual"),
        hsl_shift_rgb(colours, hue=hue, method="hsl"),
    )


@pytest.mark.parametrize("hue", [15, 30, 90])
def test_a_range_saturation_edit_leaves_other_hues_rotation_byte_identical(hue):
    """With a Reds saturation edit, every colour Reds does not reach still
    goes through the chroma scale, at factor exactly 1, so the scale must
    return it unchanged to the bit. Hue alone skips the scale entirely, so
    this is the test that holds `_scale_chroma` to its exact-at-1 form."""
    cube = _step_17_cube()
    hues = np.array(
        [[colorsys.rgb_to_hls(*(c / 255.0 for c in px))[0] * 360.0 for px in row] for row in cube]
    )
    chroma = (cube.max(axis=-1).astype(float) - cube.min(axis=-1)) / 255.0
    reds = DEFAULT_RANGE_BOUNDS["reds"]
    untouched = hue_range_weights(hues, reds) * np.minimum(1.0, chroma / CHROMA_RAMP) == 0
    assert untouched.sum() > 2000
    out = hsl_shift_ranges_rgb(cube, hue=hue, ranges=(HueRangeEdit(reds, saturation=50),))
    expected = _reference_hue_rotation(cube, hue)
    np.testing.assert_array_equal(out[untouched], expected[untouched])


def test_hsl_shift_rgb_matches_the_reference_port_across_many_random_pixels():
    """Random colours and knob combinations, every knob at once, against the
    per-pixel port of both methods. Within one level: the port and the
    routine round the same float maths, done in a different order."""
    rng = np.random.default_rng(20260901)
    for _ in range(20):
        rgb = rng.integers(0, 256, size=(30, 3), dtype=np.uint8)
        hue = int(rng.integers(-180, 181))
        saturation = int(rng.integers(-100, 101))
        lightness = int(rng.integers(-100, 101))
        for method, port in (
            ("perceptual", hue_saturation_reference.apply_perceptual),
            ("hsl", hue_saturation_reference.apply_hsl),
        ):
            fast = hsl_shift_rgb(
                rgb, hue=hue, saturation=saturation, lightness=lightness, method=method
            )
            reference = port(rgb, hue, saturation, lightness)
            difference = np.abs(fast.astype(int) - reference.astype(int)).max()
            assert difference <= 1, (method, hue, saturation, lightness)


def test_a_range_only_step_through_the_operation_matches_the_pre_band_digest():
    """The six ranges edited at default bounds and bands, through `apply` on
    the grid document, land on the digest the maths alone gave before bands
    existed (`tests/test_hue_ranges.py`)."""
    from tests.test_hue_ranges import PRE_BAND_EDITS, PRE_BAND_GOLDENS

    values = {
        option_name(range_name, knob): amount
        for range_name, amounts in zip(RANGE_NAMES, PRE_BAND_EDITS)
        for knob, amount in zip(DELTA_KNOBS, amounts)
    }
    values.update({name: HUE_SATURATION_SCHEMA[name].default for name in BAND_NAMES})
    document = _grid_document()
    assert HueSaturationOperation().apply(document, values) is True
    rgb = np.ascontiguousarray(document.layers[0].pixels[:, :, :3])
    assert hashlib.sha256(rgb.tobytes()).hexdigest() == PRE_BAND_GOLDENS["perceptual"]


def test_a_lightness_band_through_the_operation_reaches_only_dark_reds():
    document = _rgba_document(np.array([[[120, 10, 10], [255, 150, 150]]], dtype=np.uint8))
    before = document.layers[0].pixels.copy()
    values = {"reds_hue": 60, "reds_lightness_high": 40}
    assert HueSaturationOperation().apply(document, values) is True
    after = document.layers[0].pixels
    assert not np.array_equal(after[0, 0], before[0, 0])
    np.testing.assert_array_equal(after[0, 1], before[0, 1])
