import numpy as np
import pytest

from daubed.core.document import blank_document
from daubed.core.geometry import Size
from daubed.ops.photo_adjustments import (
    ExposureOperation,
    ShadowsHighlightsOperation,
    VibranceOperation,
)


def _transform(operation, values, rgb):
    doc = blank_document(Size(1, 1))
    return operation().preview_transform(values, doc)(np.asarray(rgb, dtype=np.uint8))


def test_vibrance_prefers_muted_colours_without_tinting_gray():
    rgb = [(191, 64, 64), (242, 13, 13), (98, 98, 98), (255, 0, 0)]
    out = _transform(VibranceOperation, {"amount": 10}, rgb)
    np.testing.assert_array_equal(out, [(194, 61, 61), (243, 12, 12), rgb[2], rgb[3]])
    gray = _transform(VibranceOperation, {"amount": -100}, rgb)
    np.testing.assert_array_equal(gray, [(128, 128, 128)] * 2 + [rgb[2], (128, 128, 128)])


@pytest.mark.parametrize(("ev", "expected"), [(1, [90, 176, 255]), (-1, [44, 92, 167])])
def test_exposure_stops_are_in_linear_light(ev, expected):
    result = _transform(ExposureOperation, {"exposure": ev}, [(64, 128, 227), (0, 0, 0)])
    np.testing.assert_array_equal(result, [expected, [0, 0, 0]])


@pytest.mark.parametrize("key, moving, untouched", [
    ("shadows", slice(1, 127), slice(128, None)),
    ("highlights", slice(129, 255), slice(None, 128)),
])
@pytest.mark.parametrize("sign", [-1, 1])
def test_tone_controls_move_only_their_half_and_keep_the_ramp_monotone(
    key, moving, untouched, sign
):
    ramp = np.repeat(np.arange(256, dtype=np.uint8)[:, None], 3, axis=1)
    out = _transform(ShadowsHighlightsOperation, {key: 100 * sign}, ramp)
    np.testing.assert_array_equal(out[untouched], ramp[untouched])
    np.testing.assert_array_equal(out[[0, 127, 128, 255]], ramp[[0, 127, 128, 255]])
    delta = out[moving, 0].astype(int) - ramp[moving, 0]
    assert np.all(sign * delta >= 0) and np.max(sign * delta) > 8
    assert np.all(np.diff(out[:, 0].astype(int)) >= 0)


def test_shadows_highlights_contracts_near_gamut_colours_toward_gray():
    # A green-heavy near-gamut colour whose brightening would otherwise clip G.
    out = _transform(ShadowsHighlightsOperation, {"highlights": 100}, [[27, 255, 100]])
    assert out[0, 1] == 255
    assert out[0, 0] > 27 and out[0, 2] > 100
    # With independent clipping and a common gain, B would barely move, and R even less.
    assert out[0, 0] > 50
