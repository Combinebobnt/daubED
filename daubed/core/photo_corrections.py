"""Photo tone math in sRGB and linear light, independent of documents and Qt.

Shadows/Highlights and Local Contrast measure tone in encoded Rec.709
luminance. They change linear luminance by scaling the channels together,
then contract overbright colours toward the target gray instead of clipping
individual channels. This preserves the target luminance even at the gamut
boundary. Inputs already at the target tone retain their original bytes.
"""

import math

import numpy as np

from daubed.core.gradient_map import linear_to_srgb, srgb_to_linear
from daubed.core.palette_ops import _hls_to_rgb, _rgb_to_hls

LUMA_WEIGHTS = (0.2126, 0.7152, 0.0722)
LINEAR_LEVELS = srgb_to_linear(np.arange(256))
LINEAR_LEVELS.flags.writeable = False
_RGB_CHUNK = 65536


def rounded_byte(values):
    return np.floor(np.clip(values, 0, 255) + 0.5).astype(np.uint8)


def smoothstep(lo, hi, values):
    u = np.clip((values - lo) / (hi - lo), 0, 1)
    return u * u * (3 - 2 * u)


def chunk_rgb(rgb, transform):
    """Limit float working sets without flattening a potentially strided crop."""
    shape = rgb.shape[:-1]
    count = math.prod(shape)
    if count <= _RGB_CHUNK:
        return transform(rgb)
    out = np.empty_like(rgb)
    for axis, length in enumerate(shape):
        count //= length
        if count <= _RGB_CHUNK:
            break
    step = _RGB_CHUNK // count
    for prefix in np.ndindex(shape[:axis]):
        for start in range(0, length, step):
            chunk = prefix + (slice(start, start + step),)
            out[chunk] = transform(rgb[chunk])
    return out


def vibrance_rgb(rgb, amount):
    """Scale HSL saturation, with a larger fractional boost for muted colours."""
    if amount == -1:
        # In byte space a half-byte lightness is exact, even for odd sums.
        gray = (rgb.max(axis=-1).astype(np.uint16) + rgb.min(axis=-1) + 1) // 2
        return np.repeat(gray[..., None], 3, axis=-1).astype(np.uint8)
    h, light, s = _rgb_to_hls(rgb.astype(np.float64) / 255)
    new_s = s + amount * s * (1 - s) if amount >= 0 else s * (1 + amount)
    return rounded_byte(255 * _hls_to_rgb(h, light, new_s))


def gain_tables(gains):
    """Independent linear-light gains, frozen into three byte LUTs."""
    return rounded_byte(linear_to_srgb(np.asarray(gains)[:, None] * LINEAR_LEVELS))


def linear_luminance(linear):
    r, g, b = LUMA_WEIGHTS
    return linear[..., 0] * r + linear[..., 1] * g + linear[..., 2] * b


def encode_tone(luminance):
    return linear_to_srgb(luminance) / 255


def map_tone(rgb, linear, luminance, tone, target):
    """Encode a target tone without hue shifts from independent clipping.

    The overflow pull is the one in `tone_curve._rescale_luma_chunk`, in
    linear light with a ceiling of 1 instead of 255."""
    if np.array_equal(tone, target):
        return rgb
    y = srgb_to_linear(target * 255)
    scale = np.divide(y, luminance, out=np.zeros_like(y), where=luminance > 0)
    scaled = linear * scale[..., None]
    np.copyto(scaled, y[..., None], where=(luminance == 0)[..., None])
    peak = np.max(scaled, axis=-1)
    overflow = peak > 1
    if np.any(overflow):
        gray = y[overflow, None]
        scaled[overflow] = gray + (scaled[overflow] - gray) * (
            (1 - gray) / (peak[overflow, None] - gray)
        )
    out = rounded_byte(linear_to_srgb(scaled))
    np.copyto(out, rgb, where=(tone == target)[..., None])
    return out


def shadows_highlights_rgb(rgb, shadows, highlights):
    linear = LINEAR_LEVELS[rgb]
    luminance = linear_luminance(linear)
    tone = encode_tone(luminance)
    ws = 1 - smoothstep(0, 0.5, tone)
    wh = smoothstep(0.5, 1, tone)
    target = tone + 0.5 * tone * (1 - tone) * (shadows * ws + highlights * wh)
    return map_tone(rgb, linear, luminance, tone, target)
