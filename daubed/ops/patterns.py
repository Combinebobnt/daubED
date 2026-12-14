"""Render flat patterns into the active layer, in native pixel values.

The same radius-zero kernel serves preview and Apply. It makes no selection
decisions: the shared seam masks the write, and blends through RGBA feather
coverage exactly once. An indexed cell takes its chosen index directly, even
when another entry looks identical. Grid alone copies pixels between marks.
"""

from __future__ import annotations

from functools import partial

import numpy as np

from daubed.core.options import BoolOption, ColourOption, IndexOption, IntOption, OptionState
from daubed.core.patterns import checkerboard_mask, grid_mask, maze_mask, stripes_mask
from daubed.ops.base import CATEGORY_RENDER, MENU_EFFECTS, Operation
from daubed.ops.kernel import EdgeBehaviour, SteppedKernel, apply_kernel, kernel_preview, tiled

_TILE = 256
_EDGE = EdgeBehaviour.CLAMP  # Radius zero means there are no outside reads.


def _cell_options(default: int):
    return (
        IntOption("cell_width", "Cell width", 1, 4096, default, "Width of one cell.", " px",
                  slider=True),
        IntOption("cell_height", "Cell height", 1, 4096, default, "Height of one cell.", " px",
                  slider=True),
    )


def _endpoint(key: str, name: str, index: int):
    label = f"Index {name}" if len(name) == 1 else f"{name} index"
    colour_label = f"Colour {name}" if len(name) == 1 else f"{name} colour"
    shade = 255 if index else 0
    return (
        IndexOption(
            f"index_{key}", label, 0, 255, index,
            "Palette index to write. On each destination, a number past the palette's "
            "end writes its last index without changing the saved value.",
        ),
        ColourOption(
            f"colour_{key}", colour_label, (shade, shade, shade, 255),
            "Exact RGBA to write, including transparency.",
        ),
    )


class _PatternOperation(Operation):
    menu = MENU_EFFECTS
    category = CATEGORY_RENDER
    help_page = "09-changing-the-whole-image"
    presets = True
    pointwise_window = True

    def options_schema(self):
        indices, colours = zip(*self._endpoints)
        return self._geometry + indices + colours

    def option_state(self, name, document=None):
        if document is not None:
            if name.startswith("index_") and document.palette is None:
                return OptionState(False, self.option(name), reason=(
                    "Truecolour has no palette indices. Use the colour fields instead."
                ))
            if name.startswith("colour_") and document.palette is not None:
                return OptionState(False, self.option(name), reason=(
                    "This image is indexed. Use the index fields to write exact palette entries."
                ))
        return super().option_state(name, document)

    def _kernel_for(self, document, values) -> SteppedKernel:
        geometry = {
            opt.name: opt.clamp(values.get(opt.name, opt.default)) for opt in self._geometry
        }
        mask = self._placed_mask(document, geometry)
        palette = document.palette

        def pixel(index, colour):
            if palette is None:
                return np.asarray(
                    colour.clamp(values.get(colour.name, colour.default)), dtype=np.uint8
                )
            return np.uint8(
                min(len(palette) - 1, index.clamp(values.get(index.name, index.default)))
            )

        a, *rest = (pixel(*pair) for pair in self._endpoints)
        b = rest[0] if rest else None

        def render(window, rect, step=1):
            use_a = mask(rect, step)[:, :, None]
            return np.where(use_a, a, window if b is None else b)

        return render

    def _placed_mask(self, document, geometry):
        return partial(self._mask, **geometry)

    def preview_window(self, values, document):
        kernel = tiled(self._kernel_for(document, values), radius=0, edge=_EDGE, tile=_TILE)
        return kernel_preview(document, kernel, radius=0, edge=_EDGE)

    def apply(self, document, values) -> bool:
        kernel = tiled(self._kernel_for(document, values), radius=0, edge=_EDGE, tile=_TILE)
        return apply_kernel(document, kernel, radius=0, edge=_EDGE, description=self.title[:-3])


class GridOperation(_PatternOperation):
    name = "grid"
    icon = "effect-grid"
    title = "Grid..."
    status_tip = "Draw a regular grid over the layer without replacing pixels between lines."
    _mask = staticmethod(grid_mask)
    _geometry = _cell_options(16) + (
        IntOption("line_width", "Line width", 1, 256, 1,
                  "Width of a major line, starting at each cell boundary.", " px", slider=True),
        IntOption("offset_x", "Offset X", -32768, 32767, 0,
                  "Move the grid right with a positive offset.", " px"),
        IntOption("offset_y", "Offset Y", -32768, 32767, 0,
                  "Move the grid down with a positive offset.", " px"),
        IntOption("divisions", "Divisions", 1, 16, 1,
                  "Split each cell with 1-pixel minor lines. At 1 there are none.", slider=True),
    )
    _endpoints = (_endpoint("line", "Line", 0),)


_AB = (_endpoint("a", "A", 0), _endpoint("b", "B", 1))


class CheckerboardOperation(_PatternOperation):
    name = "checkerboard"
    icon = "effect-checkerboard"
    title = "Checkerboard..."
    status_tip = "Fill with alternating rectangular cells in two colours or palette indices."
    _mask = staticmethod(checkerboard_mask)
    _geometry = _cell_options(8)
    _endpoints = _AB


class StripesOperation(_PatternOperation):
    name = "stripes"
    icon = "effect-stripes"
    title = "Stripes..."
    status_tip = "Fill with alternating bands at a chosen angle, with a width for each band."
    _mask = staticmethod(stripes_mask)
    _geometry = (
        IntOption("angle", "Angle", 0, 179, 0,
                  "Direction of the bands: 0 is horizontal, 90 vertical and 45 rises to the right.",
                  "\N{DEGREE SIGN}", slider=True),
        IntOption("width_a", "Width A", 1, 4096, 8, "Width across band A.", " px", slider=True),
        IntOption("width_b", "Width B", 1, 4096, 8, "Width across band B.", " px", slider=True),
    )
    _endpoints = _AB


class MazeOperation(_PatternOperation):
    name = "maze"
    icon = "effect-maze"
    title = "Maze..."
    status_tip = "Fill with a seeded maze. Tileable joins passages across both canvas seams."
    _geometry = (
        IntOption("cell_size", "Cell size", 4, 256, 16,
                  "Target cell pitch, including the wall. Actual cells fit the canvas.", " px",
                  slider=True),
        IntOption("wall_width", "Wall width", 1, 32, 1,
                  "Thickness of the walls. If no passage fits, the result is all wall.", " px",
                  slider=True),
        IntOption("seed", "Seed", 0, 99999, 1,
                  "Which maze to generate. Type a different seed for a different layout. "
                  "A new one is picked each time this dialog opens.",
                  slider=True, randomize_on_open=True),
        BoolOption("tileable", "Tileable", False,
                   "Open one passage across each seam when the whole canvas repeats."),
    )
    _endpoints = (_endpoint("wall", "Wall", 0), _endpoint("passage", "Passage", 1))

    def _placed_mask(self, document, geometry):
        return partial(maze_mask, size=document.size, **geometry)
