"""Directional blurs: integrate along document-space lines, rays and arcs.

The stations are frozen with the document dimensions, not the selected or
visible region. Stepped preview skips destinations, never source samples.
"""

from math import ceil, cos, hypot, radians, sin

from daubed.core.options import BoolOption, ChoiceOption, IntOption
from daubed.core.progress import Progress
from daubed.core.warp import sample_path, sample_translation_path, translation_taps
from daubed.ops.base import CATEGORY_BLUR_SHARPEN, MENU_EFFECTS, Availability, Operation
from daubed.ops.blur import INDEXED_UNAVAILABLE_REASON
from daubed.ops.warp import Gather, apply_warp, warp_preview

_TILE = 64
_CENTRE = tuple(
    IntOption(f"centre_{axis.lower()}", f"Centre {axis}", -100, 100, 0, suffix=" %",
              slider=True,
              tip=f"Move the centre from the middle to the {ends} edge at -100% and +100%.")
    for axis, ends in (("X", "left or right"), ("Y", "top or bottom"))
)
_LIMIT = ChoiceOption(
    "sample_limit", "Sample limit", (("33", "33"), ("65", "65"), ("129", "129")),
    default="65", tip="More samples make long trails smoother but take longer. "
    "Large images use a lower ceiling to bound processing time. "
    "Fewer samples can leave repeated outlines.",
)
_CARDINALS = {0: (1, 0), 90: (0, 1), 180: (-1, 0), 270: (0, -1)}


def _stations(builder, reach, limit):
    intervals = min(2 * ceil(reach / 2), limit - 1)
    return tuple((builder(i / intervals), (0.5 if i in (0, intervals) else 1) / intervals)
                 for i in range(intervals + 1))


def _motion_line(distance, angle, centered):
    angle %= 180 if centered else 360
    if angle in _CARDINALS:
        ex, ey = _CARDINALS[angle]
    else:
        turn = radians(angle)
        ex, ey = cos(turn), sin(turn)

    def station(t):
        shift = distance * (t - 0.5 if centered else -t)
        return shift * ex, shift * ey

    return station


def _zoom_ray(amount, cx, cy):
    def station(t):
        scale = t * amount
        return lambda x, y: (x + (cx - x)*scale, y + (cy - y)*scale)

    return station


def _radial_arc(angle, cx, cy):
    def station(t):
        turn = (t - 0.5) * angle
        c, s = cos(turn), sin(turn)
        return lambda x, y: (cx + (x - cx)*c - (y - cy)*s, cy + (x - cx)*s + (y - cy)*c)

    return station


class _PathBlur(Operation):
    menu = MENU_EFFECTS
    category = CATEGORY_BLUR_SHARPEN
    help_page = "09-changing-the-whole-image"
    long_running = True
    pointwise_window = True
    presets = True

    def availability(self, document):
        return Availability(True) if document.palette is None else Availability(
            False, INDEXED_UNAVAILABLE_REASON,
        )

    def options_schema(self):
        return self.controls

    def _gather(self, values, size):
        settings = {opt.name: opt.clamp(values.get(opt.name, opt.default)) for opt in self.controls}
        if size.w == size.h == 1:
            return Gather(None)
        return Gather(self._renderer(settings, size), _TILE)

    def preview_window(self, values, document):
        if not self.availability(document).enabled:
            return None
        return warp_preview(document, self._gather(values, document.size))

    def apply(self, document, values, progress: Progress) -> bool:
        if not self.availability(document).enabled:
            return False
        return apply_warp(document, self._gather(values, document.size), progress=progress,
                          description=self.title.removesuffix("..."))


class MotionBlurOperation(_PathBlur):
    name = "motion_blur"
    icon = "effect-motion-blur"
    title = "Motion Blur..."
    status_tip = "Sweep colours along a straight path. Truecolour only."
    controls = (
        IntOption("distance", "Distance", 0, 128, 12, suffix=" px", slider=True,
                  tip="Total length of the blur trail."),
        IntOption("angle", "Angle", -180, 180, 0, suffix="°", slider=True,
                  tip="0° points right. Positive angles turn clockwise."),
        BoolOption("centered", "Centred", default=True,
                   tip="Spread in both directions. Turn off to trail in the chosen direction."),
    )

    @staticmethod
    def _renderer(values, size):
        distance, angle, centered = values["distance"], values["angle"], values["centered"]
        if (not distance or (size.w == 1 and angle % 180 == 0)
                or (size.h == 1 and angle % 180 == 90)):
            return None
        stations = _stations(_motion_line(distance, angle, centered), distance, 129)
        taps = translation_taps((*offset, weight) for offset, weight in stations)

        def render(source, rect, step):
            return sample_translation_path(source, rect, taps, step=step)

        return render


class _CentredPathBlur(_PathBlur):
    preview_default = False

    def _renderer(self, values, size):
        cx = size.w / 2 + (size.w - 1) * values["centre_x"] / 200
        cy = size.h / 2 + (size.h - 1) * values["centre_y"] / 200
        farthest = hypot(max(cx - 0.5, size.w - 0.5 - cx), max(cy - 0.5, size.h - 0.5 - cy))
        station, extent = self._builder(values, cx, cy)
        reach = farthest * extent
        if not reach:
            return None
        # Retain dense trails on sprites, but bound full-layer work on photos.
        pairs = min(64, max(10, 42_000_000 // (size.w * size.h)))
        limit = (int(values["sample_limit"]) - 1) * pairs // 64
        stations = _stations(station, reach, 2 * ((limit + 1) // 2) + 1)

        def render(source, rect, step):
            return sample_path(source, rect, stations, step=step, centre=(cx, cy))

        return render


class ZoomBlurOperation(_CentredPathBlur):
    name = "zoom_blur"
    icon = "effect-zoom-blur"
    title = "Zoom Blur..."
    status_tip = "Stretch trails outward from a centre, as if zooming. Truecolour only."
    controls = (
        IntOption("amount", "Amount", 0, 50, 8, suffix=" %", slider=True,
                  tip="How much of each pixel's distance to the centre to sample."),
        *_CENTRE, _LIMIT,
    )

    @staticmethod
    def _builder(values, cx, cy):
        amount = values["amount"] / 100
        return _zoom_ray(amount, cx, cy), amount


class RadialBlurOperation(_CentredPathBlur):
    name = "radial_blur"
    icon = "effect-radial-blur"
    title = "Radial Blur..."
    status_tip = "Spin colours along arcs around a centre. Truecolour only."
    controls = (
        IntOption("angle", "Angle", 0, 90, 12, suffix="°", slider=True,
                  tip="Total angle swept around the centre."),
        *_CENTRE, _LIMIT,
    )

    @staticmethod
    def _builder(values, cx, cy):
        angle = radians(values["angle"])
        return _radial_arc(angle, cx, cy), angle
