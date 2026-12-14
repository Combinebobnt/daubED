"""Document-anchored inverse maps; sampling and writes live in `warp`.

Twist's rotation falls linearly to the farthest corner, while Swirl uses a
smooth falloff to a local rim and does not resample anything outside it.
Wobble tapers radial displacement at the centre so the lookup stays on the
same ray. Sine Wave's two directions use the original destination, not one
another's result. This keeps changing one axis independent of the other.
Jitter interpolates vectors rather than angles, keeping the displacement
inside a disk without a seam at one turn. Melt samples one scalar field
across the flow, so every point along a ray shifts the same distance.
Frosted Glass picks one integer donor in a disk, then optionally softens
around that donor. Dents bends its two axes with independent noise fields.
Kaleidoscope turns each destination into the nearest repeating basis, then
reflects across that ray. The Cartesian fold preserves exact axis-aligned
copies without reconstructing positions from a radius and angle.
Skew composes two shears before sampling, so even two maximum angles do
not collapse the plane. Perspective projects a tilted sheet. The canvas
fits within unit radius after normalization; the tilt limits give the
sheet normal n.z >= 0.5 and the FOV limit gives each inverse ray a dot
product with n of at least 0.5 - tan(25°)*sqrt(3)/2 > 0.09. No point on
the canvas can look along the plane and produce an infinite donor.
Polar Coordinates' ring reads its angle axis wrapped whatever Edge says, so
the 12 o'clock seam blends across, and its radius floor keeps the centre whole.
"""

from dataclasses import replace
from math import cos, hypot, radians, sin, sqrt, tan, tau

import numpy as np

from daubed.core.edges import EdgeBehaviour
from daubed.core.noise import (
    ST_DENTS,
    ST_FROSTED_GLASS,
    ST_JITTER_DISK,
    ST_MELT_LENGTH,
    hash32,
    hash32_grid,
    uniform,
    value_fbm,
)
from daubed.core.options import ChoiceOption, FloatOption, IntOption, OptionState
from daubed.core.progress import Progress
from daubed.core.warp import BILINEAR, NEAREST, SUPERSAMPLE
from daubed.ops.base import CATEGORY_DISTORT, MENU_EFFECTS, Operation
from daubed.ops.warp import Warp, apply_warp, warp_preview

EDGE_OPTION = ChoiceOption(
    "edge", "Edge", tuple((edge.value, edge.value.title()) for edge in EdgeBehaviour),
    default="clamp",
    tip="Reads beyond the canvas: repeat the nearest edge, wrap to the opposite edge, "
        "mirror without repeating the edge pixel, or read transparency.",
)
_TRANSPARENT_EDGE = replace(EDGE_OPTION, default="transparent")
SAMPLING_OPTION = ChoiceOption(
    "sampling", "Sampling",
    ((NEAREST, "Nearest Neighbor"), (BILINEAR, "Bilinear"), (SUPERSAMPLE, "Supersampling")),
    default=NEAREST,
    tip="Choose how to read source pixels on truecolour. Indexed images always copy one index.",
    tips=(
        (NEAREST, "Copies the nearest source pixel: hard edges and no new colours, "
                  "as on indexed images."),
        (BILINEAR, "Blends the nearest 2x2 source pixels: smooth, slightly soft."),
        (SUPERSAMPLE, "Averages four blended samples per pixel to smooth edges further."),
    ),
)
NO_CLEAR_REASON = (
    "Transparent needs a fully transparent entry in this palette. Using Clamp instead."
)
INDEXED_SAMPLING_REASON = (
    "Indexed images copy one nearest palette index per pixel, without averaging."
)
_SEED = IntOption("seed", "Seed", 0, 99999, 1, slider=True, randomize_on_open=True,
                  tip="Reuse a seed to repeat the displacement pattern. "
                      "A new one is picked each time this dialog opens.")
_CENTRE = tuple(
    IntOption(f"centre_{axis.lower()}", f"Centre {axis}", -100, 100, 0, suffix=" %",
              slider=True,
              tip=f"Move the centre from the middle toward {ends} at -100% and +100%.")
    for axis, ends in (("X", "left and right"), ("Y", "top and bottom"))
)
_ANGLE = IntOption("angle", "Angle", -360, 360, 90, suffix="°", slider=True,
                   tip="Positive turns the image clockwise; negative turns it the other way.")
_RADIUS = IntOption(
    "radius",
    "Radius",
    1,
    200,
    75,
    suffix=" %",
    slider=True,
    tip="100% is half the shorter canvas side. Pixels at and beyond the rim stay fixed.",
)


def _wave_options(suffix, amplitude, reach):
    return (
        FloatOption("amplitude" + suffix, "Amplitude", 0, 256, amplitude,
                    decimals=1, step=1, suffix=" px", slider=True,
                    tip=f"How far to shift {reach}."),
        FloatOption("wavelength" + suffix, "Wavelength", 2, 4096, 32,
                    decimals=1, step=1, suffix=" px", slider=True,
                    tip=f"Distance between repeats {reach}."),
        IntOption("phase" + suffix, "Phase", 0, 360, 0, suffix="°", slider=True,
                  tip="Starting point in the wave cycle. 0 and 360 give the same result."),
    )


def _centre(size, values):
    return (size.w / 2 + (size.w - 1) * values["centre_x"] / 200,
            size.h / 2 + (size.h - 1) * values["centre_y"] / 200)


def _rotation(cx, cy, angle, radius, *, smooth):
    if not angle or not radius:
        return None
    turn = radians(-angle)  # inverse turn in y-down coordinates

    def mapper(x, y):
        dx, dy = x - cx, y - cy
        r = np.hypot(dx, dy)
        t = np.minimum(r / radius, 1)
        falloff = 1 - (t*t*(3 - 2*t) if smooth else t)
        cos, sin = np.cos(turn * falloff), np.sin(turn * falloff)
        return (np.where(t < 1, cx + dx*cos - dy*sin, x),
                np.where(t < 1, cy + dx*sin + dy*cos, y))

    return mapper


def _wave_params(values, suffix=""):
    return (values["amplitude" + suffix], tau / values["wavelength" + suffix],
            radians(values["phase" + suffix] % 360))


def _lattice(coord):
    cell = np.floor(coord).astype(np.int64)
    t = coord - cell
    return cell, t*t*(3 - 2*t)


def _lerp(a, b, weight):
    return a + (b - a) * weight


def _disk(i, j, seed):
    radius = np.sqrt(uniform(hash32_grid(i, j, seed, ST_JITTER_DISK)))
    turn = tau * uniform(hash32_grid(i, j, seed, ST_JITTER_DISK | 1))
    return radius * np.cos(turn), radius * np.sin(turn)


def _smooth_disk(i, j, wx, wy, seed):
    if i.ndim == j.ndim == 2 and i.shape[0] == j.shape[1] == 1:
        # The sampler gives sparse tile axes. Hash each distinct node only once.
        ix, cols = np.unique(np.stack((i, i + 1)), return_inverse=True)
        jy, rows = np.unique(np.stack((j, j + 1)), return_inverse=True)
        left, right = cols.reshape(2, -1)
        top, bottom = rows.reshape(2, -1)

        def blend(nodes):
            if jy.size <= j.size + 1:
                # Interpolate X once per distinct lattice row, then expand Y.
                along_x = _lerp(nodes[:, left], nodes[:, right], wx)
                return _lerp(along_x[top], along_x[bottom], wy)
            # A widely stepped grid can visit two distinct rows per sample.
            # Avoid making a bigger X pass than gathering the four corners.
            a, b = top[:, None], bottom[:, None]
            return _lerp(_lerp(nodes[a, left], nodes[a, right], wx),
                         _lerp(nodes[b, left], nodes[b, right], wx), wy)

        return tuple(blend(nodes) for nodes in _disk(ix[None, :], jy[:, None], seed))
    # Paired coordinates may be broadcastable without forming a Cartesian grid.
    corners = (_disk(i + di, j + dj, seed) for di, dj in ((0, 0), (1, 0), (0, 1), (1, 1)))
    return tuple(_lerp(_lerp(a, b, wx), _lerp(c, d, wx), wy) for a, b, c, d in zip(*corners))


def _jitter(amount, spacing, seed):
    def mapper(x, y):
        if spacing == 1:
            dx, dy = _disk(np.floor(x), np.floor(y), seed)
        else:
            i, wx = _lattice((x - 0.5) / spacing)
            j, wy = _lattice((y - 0.5) / spacing)
            dx, dy = _smooth_disk(i, j, wx, wy, seed)
        return x - amount*dx, y - amount*dy

    return mapper


def _melt(amount, spacing, seed, angle):
    angle %= 360
    if angle % 90 == 0:
        dx, dy = ((1, 0), (0, 1), (-1, 0), (0, -1))[angle // 90]
    else:
        dx, dy = cos(radians(angle)), sin(radians(angle))

    def mapper(x, y):
        across = dy*(x - 0.5) if dy else -dx*(y - 0.5)
        if dx and dy:
            across = across - dx*(y - 0.5)
        i, weight = _lattice(across / spacing)
        a = uniform(hash32_grid(i, 0, seed, ST_MELT_LENGTH))
        b = uniform(hash32_grid(i+1, 0, seed, ST_MELT_LENGTH))
        length = amount * _lerp(a, b, weight)
        return x - dx*length if dx else x, y - dy*length if dy else y

    return mapper


def effective_edge(value, palette):
    """The Edge an image can honour: Transparent needs a clear palette entry."""
    if value == "transparent" and palette is not None and palette.transparent_index is None:
        return "clamp"
    return value


def distort_option_state(name, value, palette):
    """How the shared Edge and Sampling fields show on `palette` (None: truecolour)."""
    if palette is not None:
        if name == "sampling":
            return OptionState(False, NEAREST, INDEXED_SAMPLING_REASON)
        if name == "edge" and palette.transparent_index is None:
            return OptionState(True, effective_edge(value, palette),
                               disabled_choices=(("transparent", NO_CLEAR_REASON),))
    return OptionState(True, value)


class DistortOperation(Operation):
    menu = MENU_EFFECTS
    category = CATEGORY_DISTORT
    help_page = "09-changing-the-whole-image"
    long_running = True
    pointwise_window = True
    presets = True
    controls = ()
    edge_option = EDGE_OPTION

    def options_schema(self):
        return (self.edge_option, SAMPLING_OPTION, *self.controls)

    def upgrade_values(self, raw):
        values = super().upgrade_values(raw)
        supersample = values.pop("supersample", None)
        if "sampling" not in values and isinstance(supersample, bool):
            values["sampling"] = SUPERSAMPLE if supersample else BILINEAR
        return values

    def option_state(self, name, document=None):
        return distort_option_state(
            name, self.option(name), None if document is None else document.palette)

    def _warp(self, values, document):
        settings = {option.name: option.clamp(values.get(option.name, option.default))
                    for option in self.options_schema()}
        palette = document.palette
        return Warp(
            self._map(settings, document.size),
            EdgeBehaviour(effective_edge(settings["edge"], palette)),
            sampling=NEAREST if palette is not None else settings.get("sampling", BILINEAR),
            clear_index=None if palette is None else palette.transparent_index,
            box_mix=self._box_mix(settings) if palette is None else 0,
            edge_x=self._edge_x(settings),
        )

    @staticmethod
    def _box_mix(settings):
        return 0

    @staticmethod
    def _edge_x(settings):
        return None

    def preview_window(self, values, document):
        return warp_preview(document, self._warp(values, document))

    def apply(self, document, values, progress: Progress) -> bool:
        return apply_warp(document, self._warp(values, document), progress=progress,
                          description=self.title.removesuffix("..."))


class TwistOperation(DistortOperation):
    name = "twist"
    title = "Twist..."
    icon = "effect-twist"
    status_tip = "Turn pixels around a centre, with a linear falloff reaching the farthest corner."
    controls = (_ANGLE, *_CENTRE)

    @staticmethod
    def _map(values, size):
        cx, cy = _centre(size, values)
        radius = hypot(max(cx - 0.5, size.w - 0.5 - cx), max(cy - 0.5, size.h - 0.5 - cy))
        return _rotation(cx, cy, values["angle"], radius, smooth=False)


class SwirlOperation(DistortOperation):
    name = "swirl"
    title = "Swirl..."
    icon = "effect-swirl"
    status_tip = (
        "Curl pixels around a centre with smooth falloff, leaving pixels at the rim and beyond "
        "unchanged."
    )
    controls = (_ANGLE, _RADIUS, *_CENTRE)

    @staticmethod
    def _map(values, size):
        cx, cy = _centre(size, values)
        radius = min(size.w, size.h) * values["radius"] / 200
        return _rotation(cx, cy, values["angle"], radius, smooth=True)


class WobbleOperation(DistortOperation):
    name = "wobble"
    title = "Wobble..."
    icon = "effect-wobble"
    status_tip = "Ripple in concentric rings, tapering the displacement near the centre."
    controls = (*_wave_options("", 6, "along the radius"), *_CENTRE)

    @staticmethod
    def _map(values, size):
        a, freq, phase = _wave_params(values)
        if not a:
            return None
        cx, cy = _centre(size, values)

        def mapper(x, y):
            dx, dy = x - cx, y - cy
            r = np.hypot(dx, dy)
            shift = a * np.sin(freq*r + phase) / (r + a)
            return x - dx*shift, y - dy*shift

        return mapper


class JitterOperation(DistortOperation):
    name = "jitter"
    title = "Jitter / Displacement..."
    icon = "effect-jitter"
    status_tip = "Scatter pixel positions or shift random bands in one direction, like melting."
    controls = (
        ChoiceOption(
            "mode",
            "Mode",
            (("jitter", "Jitter"), ("melt", "Melt")),
            default="jitter",
            tip="Jitter scatters pixel positions. Melt shifts bands in the chosen direction.",
        ),
        FloatOption(
            "amount",
            "Amount",
            0,
            256,
            12,
            decimals=1,
            step=1,
            suffix=" px",
            slider=True,
            tip="Maximum displacement before sampling. Zero leaves pixels unchanged.",
        ),
        IntOption(
            "spacing",
            "Spacing",
            1,
            256,
            4,
            suffix=" px",
            slider=True,
            tip="Jitter: 1 px scatters pixels independently; larger values move patches together. "
            "Melt: spacing of random distances across the flow.",
        ),
        IntOption(
            "angle",
            "Melt angle",
            0,
            360,
            90,
            suffix="°",
            slider=True,
            tip="Only affects Melt. Flow is clockwise from right: 90° is down, 180° left, "
            "270° up, and 360° is the same as 0°.",
        ),
        _SEED,
    )

    @staticmethod
    def _map(values, size):
        amount, spacing, seed = values["amount"], values["spacing"], values["seed"]
        if not amount:
            return None
        if values["mode"] == "melt":
            return _melt(amount, spacing, seed, values["angle"])
        return _jitter(amount, spacing, seed)


class FrostedGlassOperation(DistortOperation):
    name = "frosted_glass"
    title = "Frosted Glass..."
    icon = "effect-frosted-glass"
    status_tip = (
        "Scatter nearby pixels and optionally soften around each source pixel on truecolour."
    )
    controls = (
        IntOption("radius", "Scatter radius", 0, 16, 3, suffix=" px", slider=True,
                  tip="Farthest distance to a source pixel. Zero leaves the image unchanged."),
        IntOption("softness", "Softness", 0, 100, 35, suffix=" %", slider=True,
                  tip="Mix each scattered pixel with its original neighbours, including alpha. "
                      "Zero copies the source pixel exactly."),
        _SEED,
    )

    def options_schema(self):
        return (self.edge_option, *self.controls)

    def option_state(self, name, document=None):
        if name == "softness" and document is not None and document.palette is not None:
            return OptionState(False, 0, "Indexed images copy one palette index without softening.")
        return super().option_state(name, document)

    @staticmethod
    def _box_mix(settings):
        return settings["softness"]

    @staticmethod
    def _map(values, size):
        radius, seed = values["radius"], values["seed"]
        if not radius:
            return None
        dx, dy = np.array([(i, j) for j in range(-radius, radius + 1)
                           for i in range(-radius, radius + 1)
                           if i*i + j*j <= radius*radius], dtype=np.int8).T
        dx.flags.writeable = dy.flags.writeable = False

        def mapper(x, y):
            h = hash32_grid(np.floor(x), np.floor(y), seed, ST_FROSTED_GLASS)
            pick = (h * np.uint64(dx.size)) >> np.uint64(32)
            return x + dx[pick], y + dy[pick]

        return mapper


class DentsOperation(DistortOperation):
    name = "dents"
    title = "Dents..."
    icon = "effect-dents"
    status_tip = "Bend nearby pixels together around uneven patches of displacement."
    controls = (
        IntOption("scale", "Scale", 2, 256, 32, suffix=" px", slider=True,
                  tip="Spacing of the broadest bends. Larger values spread them out."),
        FloatOption("strength", "Strength", 0, 64, 16, decimals=1, step=1, suffix=" px",
                    slider=True,
                    tip="Maximum distance to a source position. Zero leaves the image unchanged."),
        IntOption("roughness", "Roughness", 0, 100, 35, suffix=" %", slider=True,
                  tip="Weight of finer bends. Zero keeps only the broadest features."),
        _SEED,
    )

    @staticmethod
    def _map(values, size):
        strength = values["strength"]
        if not strength:
            return None
        scale, roughness, seed = values["scale"], values["roughness"], values["seed"]
        seed_x, seed_y = (hash32(0, 0, seed, ST_DENTS | axis) for axis in (0, 1))
        reach = strength / sqrt(2)

        def mapper(x, y):
            xs, ys = x.ravel() - 0.5, y.ravel() - 0.5
            fx = value_fbm(xs, ys, scale=scale, roughness=roughness, seed=seed_x)
            fy = value_fbm(xs, ys, scale=scale, roughness=roughness, seed=seed_y)
            return x + reach*(2*fx - 1), y + reach*(2*fy - 1)

        return mapper


class SineWaveOperation(DistortOperation):
    name = "sine_wave"
    title = "Sine Wave..."
    icon = "effect-sine-wave"
    status_tip = "Shift rows horizontally and columns vertically with independent sine waves."
    controls = (*_wave_options("_x", 8, "left or right (repeats down the rows)"),
                *_wave_options("_y", 0, "up or down (repeats across the columns)"))
    dialog_sections = (
        ("Horizontal", ("amplitude_x", "wavelength_x", "phase_x")),
        ("Vertical", ("amplitude_y", "wavelength_y", "phase_y")),
    )

    @staticmethod
    def _map(values, size):
        ax, fx, px = _wave_params(values, "_x")
        ay, fy, py = _wave_params(values, "_y")
        if not (ax or ay):
            return None

        def mapper(x, y):
            return (x - ax*np.sin(fx*(y - 0.5) + px) if ax else x,
                    y - ay*np.sin(fy*(x - 0.5) + py) if ay else y)

        return mapper


def _kaleidoscope_basis(numerator, segments):
    # Exact components keep nearest-index ties from slipping across a pixel edge.
    if numerator % (30 * segments) == 0:
        h, s = 0.5, sqrt(3) / 2
        return (
            (1, 0),
            (s, h),
            (h, s),
            (0, 1),
            (-h, s),
            (-s, h),
            (-1, 0),
            (-s, -h),
            (-h, -s),
            (0, -1),
            (h, -s),
            (s, -h),
        )[numerator // (30 * segments)]
    if numerator % (90 * segments) == 45 * segments:
        s = sqrt(0.5)
        return ((s, s), (-s, s), (-s, -s), (s, -s))[numerator // (90 * segments)]
    angle = radians(numerator / segments)
    return cos(angle), sin(angle)


class KaleidoscopeOperation(DistortOperation):
    name = "kaleidoscope"
    title = "Kaleidoscope..."
    icon = "effect-kaleidoscope"
    status_tip = "Reflect one wedge around a centre to make a repeating radial pattern."
    controls = (
        IntOption("segments", "Segments", 2, 16, 4, slider=True,
                  tip="Number of mirrored pairs. Each pair makes two visible wedges."),
        IntOption("rotation", "Rotation", -360, 360, 0, suffix="°", slider=True,
                  tip="Positive turns the pattern clockwise without rotating the source wedge."),
        *_CENTRE,
    )

    @staticmethod
    def _map(values, size):
        if size.w == size.h == 1:
            return None
        cx, cy = _centre(size, values)
        segments = values["segments"]
        period = tau / segments
        # Equivalent integer rotations build the very same bases.
        phase = (values["rotation"] * segments) % 360
        rotation = period * phase / 360
        cosines, sines = np.array([_kaleidoscope_basis(phase + 360*k, segments)
                                  for k in range(segments)]).T

        def mapper(x, y):
            dx, dy = x - cx, y - cy
            basis = np.floor((np.arctan2(dy, dx) - rotation) / period + 0.5).astype(np.intp)
            basis %= segments
            c, s = cosines[basis], sines[basis]
            u = cx + (dx*c + dy*s)
            v = cy + np.abs(dy*c - dx*s)
            fixed = (phase == 0) & (basis == 0) & (dy >= 0)
            return np.where(fixed, x, u), np.where(fixed, y, v)

        return mapper


class PolarCoordinatesOperation(DistortOperation):
    name = "polar_coordinates"
    title = "Polar Coordinates..."
    icon = "effect-polar-coordinates"
    status_tip = "Wrap a strip into a ring around a centre, or unroll a ring into a strip."
    edge_option = _TRANSPARENT_EDGE
    controls = (
        ChoiceOption(
            "mode",
            "Mode",
            (("to_polar", "Rectangular to Polar"), ("to_rectangular", "Polar to Rectangular")),
            default="to_polar",
            tip="Rectangular to Polar bends the top row into the centre and the side "
            "edges together at 12 o'clock. Polar to Rectangular unrolls that ring.",
        ),
        IntOption(
            "radius",
            "Radius",
            1,
            200,
            100,
            suffix=" %",
            slider=True,
            tip="Ring size: 100% is half the shorter canvas side, 142% reaches a square's corners.",
        ),
        IntOption(
            "rotation",
            "Rotation",
            -360,
            360,
            0,
            suffix="°",
            slider=True,
            tip="Positive turns the ring clockwise.",
        ),
        *_CENTRE,
    )

    @staticmethod
    def _edge_x(settings):
        return EdgeBehaviour.WRAP if settings["mode"] == "to_polar" else None

    @staticmethod
    def _map(values, size):
        w, h = size.w, size.h
        if w == h == 1:
            return None
        cx, cy = _centre(size, values)
        ring = min(w, h) / 2 * values["radius"] / 100
        turn = radians(values["rotation"])
        if values["mode"] == "to_polar":
            def mapper(x, y):
                dx, dy = x - cx, y - cy
                # Anticlockwise from 12 o'clock, so the strip is not mirrored.
                u = np.mod((np.arctan2(-dx, -dy) + turn) / tau, 1.0) * w
                return u, np.maximum(np.hypot(dx, dy) / ring * h, 0.5)

            return mapper

        def inside(c, size):
            # A rim touching the canvas edge reads whole pixels, not a sliver past it.
            return np.where((c >= 0) & (c <= size), np.clip(c, 0.5, size - 0.5), c)

        def mapper(x, y):
            theta = tau * x / w - turn
            r = y / h * ring
            return inside(cx - r * np.sin(theta), w), inside(cy - r * np.cos(theta), h)

        return mapper


def _shear_coefficient(angle):
    # At ±45° an integer donor edge must not round down to the previous index.
    return angle / 45 if abs(angle) == 45 else tan(radians(angle))


class SkewOperation(DistortOperation):
    name = "skew"
    title = "Skew..."
    icon = "effect-skew"
    status_tip = "Slant around the canvas centre, applying horizontal skew before vertical skew."
    edge_option = _TRANSPARENT_EDGE
    controls = (
        IntOption("angle_x", "Horizontal", -45, 45, 0, suffix="°", slider=True,
                  tip="Positive shifts lower rows right. Horizontal skew is applied first."),
        IntOption("angle_y", "Vertical", -45, 45, 0, suffix="°", slider=True,
                  tip="Positive shifts columns on the right down, after horizontal skew."),
    )

    @staticmethod
    def _map(values, size):
        ax, ay = values["angle_x"], values["angle_y"]
        if not (ax or ay) or size.w == size.h == 1:
            return None
        cx, cy = size.w / 2, size.h / 2
        kx, ky = _shear_coefficient(ax), _shear_coefficient(ay)

        def mapper(x, y):
            dx, dy = x - cx, y - cy
            sy = dy - ky*dx
            sx = dx - kx*sy
            return cx + sx, cy + sy

        return mapper


class Perspective3DOperation(DistortOperation):
    name = "perspective_3d"
    title = "3D Perspective..."
    icon = "effect-perspective-3d"
    status_tip = (
        "Tilt a flat image around the canvas centre so near edges appear larger than far edges."
    )
    edge_option = _TRANSPARENT_EDGE
    controls = (
        IntOption("tilt_x", "Tilt X", -45, 45, 0, suffix="°", slider=True,
                  tip="Positive tilts the bottom away. Tilt X is applied first."),
        IntOption("tilt_y", "Tilt Y", -45, 45, 0, suffix="°", slider=True,
                  tip="Positive tilts the right away when used alone. Tilt Y follows Tilt X."),
        IntOption("fov", "Field of view", 15, 50, 35, suffix="°", slider=True,
                  tip="Measured across the flat canvas diagonal. Higher values exaggerate "
                      "near and far edges at the same tilt; no effect without tilt."),
    )

    @staticmethod
    def _map(values, size):
        ax, ay = values["tilt_x"], values["tilt_y"]
        if not (ax or ay) or size.w == size.h == 1:
            return None
        cx, cy = size.w / 2, size.h / 2
        radius = hypot(cx, cy)
        ax, ay = radians(ax), radians(-ay)
        rx = np.array(((1, 0, 0), (0, cos(ax), -sin(ax)), (0, sin(ax), cos(ax))))
        ry = np.array(((cos(ay), 0, sin(ay)), (0, 1, 0), (-sin(ay), 0, cos(ay))))
        rotation = ry @ rx
        t = tan(radians(values["fov"] / 2))
        # Project a normalized source: xy comes from the rotation, w from camera depth.
        forward = np.column_stack((rotation[:, :2], (0, 0, 1)))
        forward[2, :2] *= t
        (a, b, _), (c, d, _), (g, h, _) = np.linalg.inv(forward)

        def mapper(x, y):
            dx, dy = (x - cx) / radius, (y - cy) / radius
            scale = radius / (1 + g*dx + h*dy)
            return cx + (a*dx + b*dy)*scale, cy + (c*dx + d*dy)*scale

        return mapper
