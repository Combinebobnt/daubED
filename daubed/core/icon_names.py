"""The icon vocabulary, and the one route around it an addon may take.

Qt-free so that `daubed.ops` can check an operation's `icon` at registration
without importing a GUI toolkit: `ui/icons.py`, where the policy is argued,
imports `QIcon` and so cannot be reached from `ops/`. That module re-exports
`ICON_NAMES`, so nothing that asks for an icon needed to change.

Nothing here draws or decodes anything. `check_addon_icon_file` reads a PNG's
first 24 bytes and nothing else, so an addon naming a huge or hostile file is
refused before anything is allocated on its behalf.
"""

from __future__ import annotations

import os
import struct
from pathlib import Path

#: Every icon name the program may ask for, and every name `ICON_SHAPES` has
#: artwork for: a test pins that the two are the same set.
#:
#: Closed, and staying closed: `daubed/ui/icons.py`'s module docstring says
#: what reopening it would cost. An addon that ships its own artwork names a
#: file with `ADDON_ICON_PREFIX` instead, and never adds a name here.
ICON_NAMES = (
    "file-new",
    "file-open",
    "file-save",
    "file-save-as",
    "file-save-all",
    "file-close",
    "edit-undo",
    "edit-redo",
    "value-reset",
    "edit-cut",
    "edit-copy",
    "edit-paste",
    "selection-copy",
    "selection-paste",
    "selection-erase",
    "select-all",
    "select-none",
    "select-feather",
    "edit-commit",
    "edit-preferences",
    "view-zoom-in",
    "view-zoom-out",
    "view-zoom-fit",
    "view-zoom-actual",
    "view-grid",
    "view-tiling",
    "view-mirror-h",
    "view-mirror-v",
    "view-tile-h",
    "view-tile-v",
    "view-frames",
    "view-light-preview",
    "view-palette-cycle",
    "frame-prev",
    "frame-next",
    "frame-onion",
    "frame-play",
    "tool-pencil",
    "tool-brush",
    "tool-eraser",
    "tool-fill",
    "tool-recolour",
    "tool-shapes",
    "tool-line",
    "tool-text",
    "tool-gradient",
    "tool-eyedropper",
    "tool-clone",
    "tool-smudge",
    "tool-effect-brush",
    "tool-smart-fill-brush",
    "tool-liquify",
    "tool-select",
    "tool-ellipse",
    "tool-lasso",
    "tool-wand",
    "tool-move",
    "tool-bounds",
    "tool-spray",
    "tool-pan",
    "tool-zoom",
    "shape-rectangle",
    "shape-rounded_rectangle",
    "shape-ellipse",
    "shape-triangle",
    "shape-right_triangle",
    "shape-diamond",
    "shape-pentagon",
    "shape-hexagon",
    "shape-octagon",
    "shape-star_4",
    "shape-star_5",
    "shape-star_6",
    "shape-arrow_right",
    "shape-arrow_left",
    "shape-arrow_up",
    "shape-arrow_down",
    "shape-heart",
    "shape-cross",
    "image-crop",
    "image-trim",
    "image-resize",
    "image-canvas-size",
    "image-offset",
    "image-flip-h",
    "image-flip-v",
    "image-rotate-cw",
    "image-rotate-ccw",
    "image-rotate-180",
    "image-sprite-offsets",
    "image-animation",
    "palette-to-rgba",
    "palette-to-indexed",
    "palette-load",
    "palette-save",
    "palette-sort",
    "layer-add",
    "layer-remove",
    "layer-duplicate",
    "layer-merge-down",
    "layer-raise",
    "layer-lower",
    "layer-visibility",
    "layer-lock",
    "layer-unlock",
    "layer-rename",
    "layer-import",
    "strip-close",
    "strip-modified",
    "anchor-marker",
    "anchor-arrow-up",
    "anchor-arrow-up-right",
    "anchor-arrow-right",
    "anchor-arrow-down-right",
    "anchor-arrow-down",
    "anchor-arrow-down-left",
    "anchor-arrow-left",
    "anchor-arrow-up-left",
    "help-contents",
    "help-shortcuts",
    "adjust-alpha-threshold",
    "adjust-apply-colormap",
    "adjust-apply-translation",
    "adjust-auto-contrast",
    "adjust-auto-level",
    "adjust-auto-level-midtones",
    "adjust-black-and-white",
    "adjust-black-and-white-mix",
    "adjust-brightness-contrast",
    "adjust-channel-mixer",
    "adjust-color-balance",
    "adjust-colorize",
    "adjust-colour-key",
    "adjust-colour-to-alpha",
    "adjust-curves",
    "adjust-exposure",
    "adjust-gradient-map",
    "adjust-hue-saturation",
    "adjust-invert",
    "adjust-levels",
    "adjust-luma-alpha",
    "adjust-match-colours",
    "adjust-metallize",
    "adjust-posterize",
    "adjust-remove-background",
    "adjust-sepia",
    "adjust-set-alpha-max",
    "adjust-shadows-highlights",
    "adjust-shift-to-target",
    "adjust-threshold",
    "adjust-tint",
    "adjust-vibrance",
    "adjust-white-balance",
    "effect-antialias",
    "effect-bleed-edges",
    "effect-blur",
    "effect-clouds",
    "effect-crystallize",
    "effect-dents",
    "effect-drop-shadow",
    "effect-edge-detection",
    "effect-emboss",
    "effect-bevel",
    "effect-extremes-gradient",
    "effect-feather",
    "effect-frame-gradient-map",
    "effect-frame-hue-shift",
    "effect-frame-jitter",
    "effect-frosted-glass",
    "effect-glow",
    "effect-morphology",
    "effect-noise",
    "effect-normal-map",
    "effect-oil-paint",
    "effect-outline",
    "effect-panel-shift",
    "effect-pastel",
    "effect-pixelate",
    "effect-polar-coordinates",
    "effect-quantize",
    "effect-rgb-split",
    "effect-scatter",
    "effect-seamless",
    "effect-sharpen",
    "effect-jitter",
    "effect-kaleidoscope",
    "effect-perspective-3d",
    "effect-sine-wave",
    "effect-skew",
    "effect-swirl",
    "effect-twist",
    "effect-vanishing-point",
    "effect-wobble",
    "effect-smart-fill",
    "effect-relight",
    "effect-box-blur",
    "effect-motion-blur",
    "effect-radial-blur",
    "effect-surface-blur",
    "effect-zoom-blur",
    "effect-local-contrast",
    "effect-despeckle",
    "effect-simplify-regions",
    "effect-median",
    "effect-reduce-noise",
    "effect-dither",
    "effect-vignette",
    "effect-grid",
    "effect-checkerboard",
    "effect-stripes",
    "effect-maze",
)

#: Marks an icon string as an absolute path to an addon's own PNG rather than
#: a name from `ICON_NAMES`: `"addon:/path/to/icon.png"`.
ADDON_ICON_PREFIX = "addon:"

#: Largest addon icon file accepted, checked from `stat` before reading.
ADDON_ICON_MAX_BYTES = 1024 * 1024

#: Largest width or height an addon icon may declare. Menus show icons at 16px,
#: so anything past this is only a cost.
ADDON_ICON_MAX_SIDE = 256

# Signature, then the IHDR chunk's length (always 13) and type.
_PNG_HEAD = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"


def check_addon_icon_file(path: str | os.PathLike) -> None:
    """Refuse `path` as an addon icon unless it is a small PNG, raising
    `ValueError` with a message worded for whoever wrote the addon.

    Header only: the width and height come from the IHDR chunk in the first
    24 bytes, so a file declaring 100000x100000 is refused having read 24
    bytes. Whether the rest of the file decodes is the renderer's question.
    """
    shown = str(path)
    candidate = Path(path)
    if not shown or not candidate.is_absolute():
        raise ValueError(f"icon file {shown!r} must be an absolute path")
    try:
        if not candidate.is_file():
            raise ValueError(f"icon file {shown!r} does not exist or is not a file")
        size = candidate.stat().st_size
        if size > ADDON_ICON_MAX_BYTES:
            raise ValueError(
                f"icon file {shown!r} is {size} bytes, over the "
                f"{ADDON_ICON_MAX_BYTES} byte limit"
            )
        with candidate.open("rb") as handle:
            head = handle.read(24)
    except OSError as exc:
        raise ValueError(f"icon file {shown!r} could not be read: {exc.strerror or exc}") from exc
    if len(head) < 24 or not head.startswith(_PNG_HEAD):
        raise ValueError(f"icon file {shown!r} is not a PNG image")
    width, height = struct.unpack(">II", head[16:24])
    if not (1 <= width <= ADDON_ICON_MAX_SIDE and 1 <= height <= ADDON_ICON_MAX_SIDE):
        raise ValueError(
            f"icon file {shown!r} is {width}x{height}; an icon must be between "
            f"1x1 and {ADDON_ICON_MAX_SIDE}x{ADDON_ICON_MAX_SIDE}"
        )
