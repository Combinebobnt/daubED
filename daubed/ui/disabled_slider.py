"""Dim a disabled slider as a whole, since Fusion greys only its fill.

Measured under this program's Light and Dark themes: disabling a Fusion
`QSlider` turns the filled part of the groove from Highlight to grey and
changes nothing else. The handle and the empty groove are pixel-identical
enabled and disabled, because Fusion paints both from `QPalette.Button` and
its standard palette gives Disabled Button the same colour as Active. At the
minimum there is no fill at all, so the whole control looks live beside a
greyed spin box.

**Opacity, not a palette role.** Setting the disabled option's Button to Mid
or Midlight also repaints the empty groove, which comes out *heavier* than the
enabled one under Light and barely moves the handle under Dark (Button there
already sits on Window). Drawing the control at reduced opacity dims fill,
groove and handle together, reads the same way the greyed spin box beside it
does, and takes no colour from anywhere, so System, Light and Dark need no
second code path.

**Drawn into a layer, then blended once.** `QPainter.setOpacity` applies per
primitive, so painting straight through it lets the groove show through the
translucent handle as a line across it.

**A `QProxyStyle` override, not a stylesheet**, for the reasons
`dock_grip`'s docstring gives: a stylesheet on a slider sub-control switches
the whole slider to stylesheet rendering, so it would change shape as well as
colour.
"""

from __future__ import annotations

from PyQt5.QtCore import Qt
from PyQt5.QtGui import QPainter, QPixmap
from PyQt5.QtWidgets import QProxyStyle, QStyle

#: How opaque a disabled slider is painted. Chosen by eye against the greyed
#: spin box in both themes: 0.4 was still legible as a slider, lower washes it out.
DISABLED_OPACITY = 0.4


class DisabledSliderStyle(QProxyStyle):
    """Paints a disabled `CC_Slider` into a layer and blends it at
    `DISABLED_OPACITY`; everything else goes straight to the base style."""

    def drawComplexControl(self, control, option, painter, widget=None) -> None:
        if control != QStyle.CC_Slider or option.state & QStyle.State_Enabled:
            super().drawComplexControl(control, option, painter, widget)
            return
        rect = option.rect
        if rect.isEmpty():
            return
        device = painter.device()
        dpr = device.devicePixelRatioF() if device is not None else 1.0
        layer = QPixmap(rect.size() * dpr)
        layer.setDevicePixelRatio(dpr)
        layer.fill(Qt.transparent)
        layer_painter = QPainter(layer)
        try:
            layer_painter.setRenderHints(painter.renderHints())
            layer_painter.translate(-rect.topLeft())
            super().drawComplexControl(control, option, layer_painter, widget)
        finally:
            layer_painter.end()
        painter.save()
        try:
            painter.setOpacity(painter.opacity() * DISABLED_OPACITY)
            painter.drawPixmap(rect.topLeft(), layer)
        finally:
            painter.restore()


def wrap(style: QStyle) -> DisabledSliderStyle:
    """Put `style` behind the disabled-slider proxy. Ownership as for
    `dock_grip.wrap`: the proxy takes `style`, the application takes the proxy."""
    return DisabledSliderStyle(style)
