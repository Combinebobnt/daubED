"""Project a plane toward a chosen point on an axis-aligned horizon.

Divide the near edge's horizon distance by the destination's to get the
inverse scale. Scaling across about the vanishing point and mapping depth
linearly in that scale makes a homography: straight lines stay straight,
and the near edge maps onto itself. The same map works for walls by
swapping axes. Unlike an ordinary Warp, a ray on or past the horizon has
no donor at all. On the front side, whole canvas percentages put every
nonzero centre-to-horizon distance at least 0.01 px from zero. The relative
epsilon also protects callers supplying fractional percentages directly.
"""

from dataclasses import dataclass, replace
from math import log1p

import numpy as np

from daubed.core.edges import EdgeBehaviour
from daubed.core.footprint import _blend_fill, drop_pyramid_cache, pyramid_for, sample_footprint
from daubed.core.options import ChoiceOption, ColourOption, IndexOption, IntOption, OptionState
from daubed.core.progress import Progress
from daubed.core.warp import BILINEAR, NEAREST, _accumulate, _gather, _straight_bytes
from daubed.ops.base import CATEGORY_DISTORT, MENU_EFFECTS, Operation
from daubed.ops.distort import EDGE_OPTION, SAMPLING_OPTION, distort_option_state, effective_edge
from daubed.ops.warp import Gather, apply_warp, warp_preview

FILTERED = "filtered"
_CLEAR = (0, 0, 0, 0)
_HORIZON_NO_CLEAR = "This palette has no fully transparent entry. Using Fill index instead."
_SCHEMA = (
    ChoiceOption(
        "near_edge",
        "Near edge",
        (("bottom", "Bottom"), ("top", "Top"), ("left", "Left"), ("right", "Right")),
        "bottom",
        tip="Anchor the plane at the bottom for a floor, top for a ceiling, or either side for a "
            "wall.",
    ),
    IntOption(
        "vanish_x",
        "Vanishing X",
        0,
        100,
        50,
        suffix=" %",
        slider=True,
        tip="Vanishing point across the canvas. 0% is the left edge, 100% the right edge.",
    ),
    IntOption(
        "vanish_y",
        "Vanishing Y",
        0,
        100,
        30,
        suffix=" %",
        slider=True,
        tip="Vanishing point down the canvas. 0% is the top edge, 100% the bottom edge.",
    ),
    IntOption(
        "far_edge",
        "Far edge",
        1,
        99,
        25,
        suffix=" %",
        slider=True,
        tip="Size of the far edge as a percentage of the near edge. Lower values recede farther.",
    ),
    replace(EDGE_OPTION, default="wrap"),
    replace(
        SAMPLING_OPTION,
        choices=(*SAMPLING_OPTION.choices[:2], (FILTERED, "Filtered")),
        default=FILTERED,
        tips=(
            *SAMPLING_OPTION.tips[:2],
            (FILTERED, "Averages a wider area in the distance to reduce moire."),
        ),
    ),
    ChoiceOption(
        "beyond",
        "Beyond horizon",
        (("transparent", "Transparent"), ("fill", "Fill")),
        "transparent",
        tip="Leave rays on or past the horizon clear, or use the fill colour or index.",
    ),
    ColourOption(
        "fill_colour",
        "Fill colour",
        (0, 0, 0, 255),
        tip="Colour and opacity on or past the horizon when Beyond horizon is Fill.",
    ),
    IndexOption(
        "fill_index",
        "Fill index",
        0,
        255,
        0,
        tip="Palette entry on or past the horizon when Beyond horizon is Fill.",
    ),
    IntOption(
        "fog",
        "Fog",
        0,
        99,
        0,
        suffix=" %",
        slider=True,
        tip="Blend toward the horizon fill or transparency. Sets the blend at the picture's far "
            "edge.",
    ),
)


@dataclass(frozen=True)
class _Plane:
    wall: bool
    near: int
    horizon: float
    across: float
    extent: int
    far: int

    @property
    def span(self):
        return (100 - self.far) / self.far

    def nearest(self, x, y, valid):
        """Floor the rational donors exactly, including on far and wrap boundaries."""
        a, depth = (y, x) if self.wall else (x, y)
        reach = round(100 * (self.near - self.horizon))
        direction = 1 if reach > 0 else -1
        distance = 100 * depth + 50 - round(100 * self.horizon)
        distance = np.where(valid, distance, direction)
        across = round(100 * self.across)
        a100 = 100 * a + 50
        u = (a100 * reach + across * (distance - reach)) // (100 * distance)
        denominator = (100 - self.far) * distance
        v = self.near + (-direction * self.extent * self.far * (reach - distance)) // denominator
        return (v, u) if self.wall else (u, v)

    def sample(self, x, y, *, derivatives=True):
        a, depth = (y, x) if self.wall else (x, y)
        reach = self.near - self.horizon
        distance = depth - self.horizon
        valid = distance * reach > reach**2 * 2**-40
        scale = np.ones_like(distance, dtype=np.float64)
        np.divide(reach, distance, out=scale, where=valid)
        d = (scale - 1) / self.span
        direction = 1 if reach > 0 else -1
        diff = a - self.across
        u = self.across + diff * scale
        v = self.near - direction * self.extent * d
        jx = jy = None
        if derivatives and reach:
            ds = -(scale**2) / reach
            da = diff * ds
            dd = -direction * self.extent * ds / self.span
            jx, jy = ((dd, da), (0, scale)) if self.wall else ((scale, 0), (da, dd))
        elif derivatives:
            jx = jy = (0, 0)
        return (v, u, valid, d, jx, jy) if self.wall else (u, v, valid, d, jx, jy)


def _plane(values, size):
    wall = values["near_edge"] in ("left", "right")
    hx, hy = size.w * values["vanish_x"] / 100, size.h * values["vanish_y"] / 100
    extent = size.w if wall else size.h
    near = extent if values["near_edge"] in ("bottom", "right") else 0
    h, a = (hx, hy) if wall else (hy, hx)
    far = values["far_edge"]
    return _Plane(wall, near, h, a, extent, far)


def _beyond(value, palette):
    if palette is not None and palette.transparent_index is None:
        return "fill"
    return value


class VanishingPointOperation(Operation):
    name = "vanishing_point"
    title = "Vanishing Point..."
    icon = "effect-vanishing-point"
    menu = MENU_EFFECTS
    category = CATEGORY_DISTORT
    help_page = "09-changing-the-whole-image"
    status_tip = "Make a picture recede toward a point, or tile it out to a horizon."
    long_running = True
    pointwise_window = True
    presets = True

    def options_schema(self):
        return _SCHEMA

    def option_state(self, name, document=None):
        value = self.option(name)
        if document is None:
            return OptionState(True, value)
        palette = document.palette
        if palette is not None:
            if name in ("sampling", "edge"):
                return distort_option_state(name, value, palette)
            if name == "fog":
                return OptionState(False, 0, "Fog blends colours. Convert to truecolour to use it.")
            if name == "fill_colour":
                return OptionState(False, value, "Use Fill index on indexed images.")
            if name == "beyond" and palette.transparent_index is None:
                return OptionState(True, _beyond(value, palette),
                                   disabled_choices=(("transparent", _HORIZON_NO_CLEAR),))
            if name == "fill_index":
                value = min(value, len(palette) - 1)
        elif name == "fill_index":
            return OptionState(False, value, "Use Fill colour on truecolour images.")
        return OptionState(True, value)

    def _gather(self, values, document):
        settings = {opt.name: opt.clamp(values.get(opt.name, opt.default)) for opt in _SCHEMA}
        plane = _plane(settings, document.size)
        revision = document.layers[document.active_index].revision
        palette = document.palette
        edge = EdgeBehaviour(effective_edge(settings["edge"], palette))
        beyond = _beyond(settings["beyond"], palette)
        indexed = palette is not None
        clear = palette.transparent_index if indexed else 0
        if indexed:
            fill = (
                clear if beyond == "transparent" else min(settings["fill_index"], len(palette) - 1)
            )
        else:
            fill = _CLEAR if beyond == "transparent" else settings["fill_colour"]
        sampling = NEAREST if indexed else settings["sampling"]
        fog = settings["fog"] if not indexed else 0
        fog_rate = log1p(-fog / 100) if fog else 0

        def render(source, rect, step):
            x = np.arange(rect.x, rect.right, step, dtype=np.int64)[None, :]
            y = np.arange(rect.y, rect.bottom, step, dtype=np.int64)[:, None]
            u, v, valid, d, jx, jy = plane.sample(
                x + 0.5, y + 0.5, derivatives=sampling == FILTERED
            )
            shape = (y.size, x.size)
            if not valid.any():
                return np.full((*shape, *source.shape[2:]), fill, dtype=np.uint8)
            # Beyond this exponent the blend rounds to the fill at byte precision.
            amount = -np.expm1(np.maximum(d * fog_rate, -40)) if fog else None
            if sampling == FILTERED:
                pyramid = pyramid_for(source, revision, edge)
                return sample_footprint(
                    source, pyramid, u, v, jx, jy, edge, valid, fill, fog=amount
                )
            if sampling == NEAREST:
                ui, vi = plane.nearest(x, y, valid)
                out = _gather(source, ui, vi, edge, clear)
                if fog:
                    acc = out.astype(np.float64)
                    acc[..., :3] *= acc[..., 3:]
                    _blend_fill(acc, fill, amount)
                    out = _straight_bytes(acc)
            elif sampling == BILINEAR:
                acc = np.zeros((*shape, 4), dtype=np.float64)
                _accumulate(source, u, v, edge, acc, 1)
                if fog:
                    _blend_fill(acc, fill, amount)
                out = _straight_bytes(acc)
            out[~np.broadcast_to(valid, shape)] = fill
            return out

        return Gather(render)

    def preview_window(self, values, document):
        return warp_preview(document, self._gather(values, document))

    def apply(self, document, values, progress: Progress) -> bool:
        try:
            return apply_warp(document, self._gather(values, document), progress=progress,
                              description="Vanishing Point")
        finally:
            drop_pyramid_cache()
