"""Operations: image transforms filed in a name-to-class registry, the way
`daubed/tools/__init__.py` files tools.

**The registry instance belongs to this module rather than to
`core.registry`.** A module-level singleton there would be registered into a
second time whenever anything re-imports this package, which
`tests/test_headless_import.py` does deliberately, and the second pass would
raise on the first name it had already seen. Mirrors the same fix
`tools/__init__.py` needed.

Qt-free, like the operations themselves. Like `tools/__init__.py`, late
registration checks for collisions against the Qt-free command table.
"""

from typing import Any, Mapping

from daubed.core.icon_names import ADDON_ICON_PREFIX, ICON_NAMES, check_addon_icon_file
from daubed.core.registry import Registry, ShadowedNameError
from daubed.ops.alpha_threshold import AlphaThresholdOperation
from daubed.ops.antialias import AntialiasOperation
from daubed.ops.apply_colormap import ApplyColormapOperation
from daubed.ops.apply_translation import ApplyTranslationOperation
from daubed.ops.auto_contrast import AutoContrastOperation
from daubed.ops.auto_level import AutoLevelMidtonesOperation, AutoLevelOperation
from daubed.ops.base import (
    CATEGORY_ALPHA,
    CATEGORY_ANIMATION,
    CATEGORY_BLUR_SHARPEN,
    CATEGORY_COLOUR,
    CATEGORY_DISTORT,
    CATEGORY_EDGES,
    CATEGORY_NOISE,
    CATEGORY_RENDER,
    CATEGORY_STYLIZE,
    CATEGORY_TEXTURE,
    CATEGORY_TONE,
    MENU_ADJUSTMENTS,
    MENU_EFFECTS,
    WRITES_ACTIVE,
    WRITES_PALETTE_ON_INDEXED,
    Availability,
    HelpEntry,
    Operation,
)
from daubed.ops.bevel import BevelOperation
from daubed.ops.black_and_white import BlackAndWhiteOperation
from daubed.ops.black_and_white_mix import BlackAndWhiteMixOperation
from daubed.ops.bleed_edges import BleedEdgesOperation
from daubed.ops.blur import BlurOperation
from daubed.ops.box_blur import BoxBlurOperation
from daubed.ops.brightness_contrast import BrightnessContrastOperation
from daubed.ops.channel_mixer import ChannelMixerOperation
from daubed.ops.clouds import CloudsOperation
from daubed.ops.color_balance import ColorBalanceOperation
from daubed.ops.colorize import ColorizeOperation
from daubed.ops.colour_key import ColourKeyOperation
from daubed.ops.colour_to_alpha import ColourToAlphaOperation
from daubed.ops.crystallize import CrystallizeOperation
from daubed.ops.curves import CurvesOperation
from daubed.ops.despeckle import DespeckleOperation
from daubed.ops.distort import (
    DentsOperation,
    FrostedGlassOperation,
    JitterOperation,
    KaleidoscopeOperation,
    Perspective3DOperation,
    PolarCoordinatesOperation,
    SineWaveOperation,
    SkewOperation,
    SwirlOperation,
    TwistOperation,
    WobbleOperation,
)
from daubed.ops.dither import DitherOperation
from daubed.ops.drop_shadow import DropShadowOperation
from daubed.ops.edge_detection import EdgeDetectionOperation
from daubed.ops.emboss import EmbossOperation
from daubed.ops.extremes_gradient import ExtremesGradientOperation
from daubed.ops.feather import FeatherOperation
from daubed.ops.frame_gradient_map import GradientMapPerFrameOperation
from daubed.ops.frame_hue_shift import HueShiftPerFrameOperation
from daubed.ops.frame_jitter import FrameJitterOperation
from daubed.ops.glow import GlowOperation
from daubed.ops.gradient_map import GradientMapOperation
from daubed.ops.hue_saturation import HueSaturationOperation
from daubed.ops.invert import InvertOperation
from daubed.ops.levels import LevelsOperation
from daubed.ops.luma_alpha import LumaAlphaOperation
from daubed.ops.match_colours import MatchColoursOperation
from daubed.ops.median import MedianOperation
from daubed.ops.metallize import MetallizeOperation
from daubed.ops.morphology import MorphologyOperation
from daubed.ops.noise import AddNoiseOperation
from daubed.ops.normal_map import NormalMapOperation
from daubed.ops.oil_paint import OilPaintOperation
from daubed.ops.outline import OutlineOperation
from daubed.ops.panel_shift import PanelShiftOperation, RgbSplitOperation
from daubed.ops.pastel import PastelOperation
from daubed.ops.path_blurs import MotionBlurOperation, RadialBlurOperation, ZoomBlurOperation
from daubed.ops.patterns import (
    CheckerboardOperation,
    GridOperation,
    MazeOperation,
    StripesOperation,
)
from daubed.ops.photo_adjustments import (
    ExposureOperation,
    ShadowsHighlightsOperation,
    VibranceOperation,
)
from daubed.ops.photo_effects import LocalContrastOperation, VignetteOperation
from daubed.ops.pixelate import PixelateOperation
from daubed.ops.posterize import PosterizeOperation
from daubed.ops.quantize import QuantizeOperation
from daubed.ops.reduce_noise import ReduceNoiseOperation
from daubed.ops.relight import RelightOperation
from daubed.ops.remove_background import RemoveBackgroundOperation
from daubed.ops.scatter import ScatterColoursOperation
from daubed.ops.seamless import SeamlessOperation
from daubed.ops.sepia import SepiaOperation
from daubed.ops.set_alpha_max import SetAlphaMaxOperation
from daubed.ops.sharpen import SharpenOperation
from daubed.ops.shift_to_target import ShiftToTargetOperation
from daubed.ops.simplify_regions import SimplifyRegionsOperation
from daubed.ops.smart_fill import SmartFillOperation
from daubed.ops.surface_blur import SurfaceBlurOperation
from daubed.ops.threshold import ThresholdOperation
from daubed.ops.tint import TintOperation
from daubed.ops.vanishing_point import VanishingPointOperation
from daubed.ops.white_balance import WhiteBalanceOperation


class IncompleteOperationError(ValueError):
    """An operation arriving after the seal did not bring what a menu row needs.

    Refused at registration rather than defaulting to a placeholder, mirroring
    `tools.IncompleteToolError`: a generic string would satisfy the check
    without meeting the reason it exists, which is that every menu item, most
    of all a disabled one, says what it is.
    """


class OperationRegistry(Registry):
    """`Registry`, plus the contract an operation filed after the seal must meet.

    **The check is on the addon tier only**, matching `ToolRegistry`: the two
    builtins below carry their title and tip on the class itself, reviewed
    alongside the rest of this file, and a later-arriving operation has no
    hand-written menu row to carry one for it.

    **`menu` is checked alongside `title` and `status_tip`, not just those
    obvious two.** An operation registered with an empty or unrecognised
    `menu` would pass a title-and-tip-only guard and then render in neither
    the Adjustments nor the Effects menu, since `_add_operations_for` walks
    `OPERATIONS.items()` once per menu and skips anything whose `menu` does
    not match: a silent no-op rather than a startup failure, on a control the
    user has no way to notice was ever offered. Left unguarded until an addon
    could actually reach this path; a `.json` operation is the first thing
    that can.

    **A name starting with the Effect Brush's fixed-entry prefix is refused.**
    The brush lists Dodge, Burn and Sponge under such keys and reads the
    Effect option as a fixed entry first, so an operation holding one would
    have a menu row and could never be painted.

    **`category` is checked for type only.** Any string is a valid label,
    since an addon may open a submenu of its own, so a misspelt one shows up
    as a visible extra submenu rather than a refusal. A non-string has no
    label to show at all, which is the one case refused here.

    **`icon` is checked in full, unlike `category`.** Empty is accepted (a
    text-only row); a name must be in the closed `ICON_NAMES`, since the
    renderer raises on any other; and an `addon:` path must pass
    `check_addon_icon_file` now, so a missing or oversized file fails the
    addon's load with its name on it rather than surfacing later while the
    menus are being built.
    """

    def register(self, entry: Any) -> None:
        name = getattr(entry, "name", None)
        if self.sealed and isinstance(name, str) and name:
            missing = [
                member
                for member in ("title", "status_tip")
                if not str(getattr(entry, member, "") or "").strip()
            ]
            if missing:
                raise IncompleteOperationError(
                    f"operation {name!r} may not be registered without a "
                    f"non-empty {' and '.join(missing)}: an operation this "
                    f"program did not ship has no menu row to carry one"
                )
            menu = getattr(entry, "menu", None)
            if menu not in (MENU_ADJUSTMENTS, MENU_EFFECTS):
                raise IncompleteOperationError(
                    f"operation {name!r} may not be registered with menu "
                    f"{menu!r}: it must be {MENU_ADJUSTMENTS!r} or "
                    f"{MENU_EFFECTS!r} or it renders in neither menu"
                )
            from daubed.tools.effect_brush import FIXED_PREFIX

            if name.startswith(FIXED_PREFIX):
                raise ShadowedNameError(
                    f"operation name {name!r} is reserved: the Effect Brush "
                    f"lists its fixed entries under keys starting {FIXED_PREFIX!r}"
                )
            if menu == MENU_EFFECTS:
                from daubed.ui.command_registry import EFFECTS_COMMANDS

                command_id = f"{menu}-{name}"
                if any(command.id == command_id for command in EFFECTS_COMMANDS):
                    raise ShadowedNameError(
                        f"effect name {name!r} is reserved: its keybind row "
                        f"would shadow the fixed command {command_id!r}"
                    )
            # Absent reads as "", the base class's own default: a top-level row.
            category = getattr(entry, "category", "")
            if not isinstance(category, str):
                raise IncompleteOperationError(
                    f"operation {name!r} may not be registered with category "
                    f"{category!r}: it must be a string, empty for a row "
                    f"outside any submenu"
                )
            # Absent reads as "", the base class's own default: no icon.
            icon = getattr(entry, "icon", "")
            if not isinstance(icon, str):
                raise IncompleteOperationError(
                    f"operation {name!r} may not be registered with icon "
                    f"{icon!r}: it must be a string, empty for no icon"
                )
            if icon.startswith(ADDON_ICON_PREFIX):
                try:
                    check_addon_icon_file(icon[len(ADDON_ICON_PREFIX):])
                except ValueError as exc:
                    raise IncompleteOperationError(
                        f"operation {name!r} may not be registered with icon "
                        f"{icon!r}: {exc}"
                    ) from exc
            elif icon and icon not in ICON_NAMES:
                raise IncompleteOperationError(
                    f"operation {name!r} may not be registered with icon "
                    f"{icon!r}: it is not a known icon name, and a file of the "
                    f"addon's own is named as {ADDON_ICON_PREFIX!r} plus an "
                    f"absolute path"
                )
        super().register(entry)


#: The container the operations are filed in. Reached directly for the
#: questions the name-to-class view cannot answer: which tier a name belongs
#: to, and what the registry's generation is.
OPERATION_REGISTRY = OperationRegistry("operation")

# Registered alphabetical by title within each menu group (Adjustments, then
# Effects), which is what a menu built straight from `OPERATIONS.items()`
# inherits for free.
OPERATION_REGISTRY.register(AlphaThresholdOperation)
OPERATION_REGISTRY.register(ApplyColormapOperation)
OPERATION_REGISTRY.register(ApplyTranslationOperation)
OPERATION_REGISTRY.register(AutoContrastOperation)
OPERATION_REGISTRY.register(AutoLevelOperation)
OPERATION_REGISTRY.register(AutoLevelMidtonesOperation)
OPERATION_REGISTRY.register(BlackAndWhiteOperation)
OPERATION_REGISTRY.register(BlackAndWhiteMixOperation)
OPERATION_REGISTRY.register(BrightnessContrastOperation)
OPERATION_REGISTRY.register(ChannelMixerOperation)
OPERATION_REGISTRY.register(ColorBalanceOperation)
OPERATION_REGISTRY.register(ColorizeOperation)
OPERATION_REGISTRY.register(ColourKeyOperation)
OPERATION_REGISTRY.register(ColourToAlphaOperation)
OPERATION_REGISTRY.register(CurvesOperation)
OPERATION_REGISTRY.register(ExposureOperation)
OPERATION_REGISTRY.register(GradientMapOperation)
OPERATION_REGISTRY.register(HueSaturationOperation)
OPERATION_REGISTRY.register(InvertOperation)
OPERATION_REGISTRY.register(LevelsOperation)
OPERATION_REGISTRY.register(LumaAlphaOperation)
OPERATION_REGISTRY.register(MatchColoursOperation)
OPERATION_REGISTRY.register(MetallizeOperation)
OPERATION_REGISTRY.register(PosterizeOperation)
OPERATION_REGISTRY.register(RemoveBackgroundOperation)
OPERATION_REGISTRY.register(SepiaOperation)
OPERATION_REGISTRY.register(SetAlphaMaxOperation)
OPERATION_REGISTRY.register(ShadowsHighlightsOperation)
OPERATION_REGISTRY.register(ShiftToTargetOperation)
OPERATION_REGISTRY.register(ThresholdOperation)
OPERATION_REGISTRY.register(TintOperation)
OPERATION_REGISTRY.register(VibranceOperation)
OPERATION_REGISTRY.register(WhiteBalanceOperation)
OPERATION_REGISTRY.register(Perspective3DOperation)
OPERATION_REGISTRY.register(AddNoiseOperation)
OPERATION_REGISTRY.register(AntialiasOperation)
OPERATION_REGISTRY.register(BleedEdgesOperation)
OPERATION_REGISTRY.register(BlurOperation)
OPERATION_REGISTRY.register(BoxBlurOperation)
OPERATION_REGISTRY.register(CloudsOperation)
OPERATION_REGISTRY.register(CrystallizeOperation)
OPERATION_REGISTRY.register(DentsOperation)
OPERATION_REGISTRY.register(DespeckleOperation)
OPERATION_REGISTRY.register(DitherOperation)
OPERATION_REGISTRY.register(DropShadowOperation)
OPERATION_REGISTRY.register(EdgeDetectionOperation)
OPERATION_REGISTRY.register(EmbossOperation)
OPERATION_REGISTRY.register(BevelOperation)
OPERATION_REGISTRY.register(ExtremesGradientOperation)
OPERATION_REGISTRY.register(FeatherOperation)
OPERATION_REGISTRY.register(FrameJitterOperation)
OPERATION_REGISTRY.register(FrostedGlassOperation)
OPERATION_REGISTRY.register(GlowOperation)
OPERATION_REGISTRY.register(GradientMapPerFrameOperation)
OPERATION_REGISTRY.register(HueShiftPerFrameOperation)
OPERATION_REGISTRY.register(KaleidoscopeOperation)
OPERATION_REGISTRY.register(SeamlessOperation)
OPERATION_REGISTRY.register(LocalContrastOperation)
OPERATION_REGISTRY.register(MedianOperation)
OPERATION_REGISTRY.register(MorphologyOperation)
OPERATION_REGISTRY.register(MotionBlurOperation)
OPERATION_REGISTRY.register(NormalMapOperation)
OPERATION_REGISTRY.register(OilPaintOperation)
OPERATION_REGISTRY.register(OutlineOperation)
OPERATION_REGISTRY.register(PanelShiftOperation)
OPERATION_REGISTRY.register(PastelOperation)
OPERATION_REGISTRY.register(PixelateOperation)
OPERATION_REGISTRY.register(PolarCoordinatesOperation)
OPERATION_REGISTRY.register(QuantizeOperation)
OPERATION_REGISTRY.register(RadialBlurOperation)
OPERATION_REGISTRY.register(ReduceNoiseOperation)
OPERATION_REGISTRY.register(RgbSplitOperation)
OPERATION_REGISTRY.register(ScatterColoursOperation)
OPERATION_REGISTRY.register(SharpenOperation)
OPERATION_REGISTRY.register(JitterOperation)
OPERATION_REGISTRY.register(SimplifyRegionsOperation)
OPERATION_REGISTRY.register(SineWaveOperation)
OPERATION_REGISTRY.register(SkewOperation)
OPERATION_REGISTRY.register(SmartFillOperation)
OPERATION_REGISTRY.register(RelightOperation)
OPERATION_REGISTRY.register(SurfaceBlurOperation)
OPERATION_REGISTRY.register(SwirlOperation)
OPERATION_REGISTRY.register(TwistOperation)
OPERATION_REGISTRY.register(VanishingPointOperation)
OPERATION_REGISTRY.register(VignetteOperation)
OPERATION_REGISTRY.register(WobbleOperation)
OPERATION_REGISTRY.register(ZoomBlurOperation)
OPERATION_REGISTRY.register(GridOperation)
OPERATION_REGISTRY.register(CheckerboardOperation)
OPERATION_REGISTRY.register(StripesOperation)
OPERATION_REGISTRY.register(MazeOperation)
OPERATION_REGISTRY.seal_builtins()

#: `Operation.name` -> the class implementing it, as a read-only live view
#: over the container above. Read-only because writing through it would be
#: registering an operation without the name check, and live rather than a
#: snapshot so a consumer holding it keeps seeing the truth.
OPERATIONS: Mapping[str, type[Operation]] = OPERATION_REGISTRY.entries()

#: `menu_layout`'s answer: `(label, op_names)` per submenu, then the names of
#: the operations sitting directly in the menu.
MenuLayout = tuple[tuple[tuple[str, tuple[str, ...]], ...], tuple[str, ...]]


def menu_layout(menu_key: str) -> MenuLayout:
    """How the operations filed under `menu_key` group into submenus.

    Qt-free, so the grouping rules are testable without a window; the menu
    builder only turns the answer into `QMenu`s. The rules:

    - Labels match after stripping whitespace and ignoring case, and the
      first registration's spelling is the one shown. Builtins register
      first, so an addon writing `"edges"` joins `Edges` rather than opening
      a second submenu beside it.
    - Submenus sort alphabetically, ignoring case. Registration order would
      put Render first among the Effects, since Add Noise registers first,
      and a sort needs no table for addon labels to fall into.
    - Inside a submenu, and among the uncategorised rows, operations keep
      registration order, which the builtins already register alphabetically.
    """
    groups: dict[str, tuple[str, list[str]]] = {}
    top_level: list[str] = []
    for name, cls in OPERATIONS.items():
        if cls.menu != menu_key:
            continue
        label = str(getattr(cls, "category", "") or "").strip()
        if not label:
            top_level.append(name)
            continue
        groups.setdefault(label.casefold(), (label, []))[1].append(name)
    submenus = tuple(
        (label, tuple(names))
        for _key, (label, names) in sorted(groups.items(), key=lambda item: item[0])
    )
    return submenus, tuple(top_level)

__all__ = [
    "ADDON_ICON_PREFIX",
    "CATEGORY_ALPHA",
    "CATEGORY_ANIMATION",
    "CATEGORY_BLUR_SHARPEN",
    "CATEGORY_COLOUR",
    "CATEGORY_DISTORT",
    "CATEGORY_EDGES",
    "CATEGORY_NOISE",
    "CATEGORY_RENDER",
    "CATEGORY_STYLIZE",
    "CATEGORY_TEXTURE",
    "CATEGORY_TONE",
    "MENU_ADJUSTMENTS",
    "MENU_EFFECTS",
    "OPERATIONS",
    "OPERATION_REGISTRY",
    "WRITES_ACTIVE",
    "WRITES_PALETTE_ON_INDEXED",
    "AddNoiseOperation",
    "AlphaThresholdOperation",
    "AntialiasOperation",
    "ApplyColormapOperation",
    "ApplyTranslationOperation",
    "AutoContrastOperation",
    "AutoLevelMidtonesOperation",
    "AutoLevelOperation",
    "Availability",
    "BlackAndWhiteMixOperation",
    "BlackAndWhiteOperation",
    "BleedEdgesOperation",
    "BlurOperation",
    "BoxBlurOperation",
    "BrightnessContrastOperation",
    "CheckerboardOperation",
    "CloudsOperation",
    "ColorBalanceOperation",
    "ColorizeOperation",
    "ColourKeyOperation",
    "CrystallizeOperation",
    "CurvesOperation",
    "DentsOperation",
    "DropShadowOperation",
    "EmbossOperation",
    "ExposureOperation",
    "BevelOperation",
    "FeatherOperation",
    "FrameJitterOperation",
    "FrostedGlassOperation",
    "GlowOperation",
    "GradientMapOperation",
    "GradientMapPerFrameOperation",
    "GridOperation",
    "HelpEntry",
    "HueSaturationOperation",
    "HueShiftPerFrameOperation",
    "IncompleteOperationError",
    "InvertOperation",
    "KaleidoscopeOperation",
    "LevelsOperation",
    "LocalContrastOperation",
    "MazeOperation",
    "MenuLayout",
    "MetallizeOperation",
    "MorphologyOperation",
    "MotionBlurOperation",
    "NormalMapOperation",
    "OilPaintOperation",
    "RadialBlurOperation",
    "ZoomBlurOperation",
    "Operation",
    "OperationRegistry",
    "OutlineOperation",
    "PanelShiftOperation",
    "PastelOperation",
    "Perspective3DOperation",
    "PixelateOperation",
    "PolarCoordinatesOperation",
    "PosterizeOperation",
    "QuantizeOperation",
    "ReduceNoiseOperation",
    "RemoveBackgroundOperation",
    "RgbSplitOperation",
    "ScatterColoursOperation",
    "SeamlessOperation",
    "SepiaOperation",
    "SharpenOperation",
    "ShadowsHighlightsOperation",
    "SetAlphaMaxOperation",
    "SimplifyRegionsOperation",
    "SkewOperation",
    "SmartFillOperation",
    "RelightOperation",
    "StripesOperation",
    "ThresholdOperation",
    "ChannelMixerOperation",
    "LumaAlphaOperation",
    "ColourToAlphaOperation",
    "MatchColoursOperation",
    "ShiftToTargetOperation",
    "TintOperation",
    "VanishingPointOperation",
    "VibranceOperation",
    "VignetteOperation",
    "WhiteBalanceOperation",
    "menu_layout",
]
