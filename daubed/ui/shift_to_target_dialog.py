"""Generated Shift to Target fields plus a readout of what the region
measures now and after, a Use Current button and a target picker."""

from PyQt5.QtWidgets import QHBoxLayout, QLabel, QPushButton

from daubed.core.target_solve import targets_from_colour
from daubed.ops.shift_to_target import NOTHING_TO_MEASURE_REASON, TARGETS, samples_of
from daubed.ui import modal_pick
from daubed.ui.operation_dialog import OperationDialog

NO_DOCUMENT = "Nothing to measure without an image."
TRANSPARENT_PICK = "That pixel is transparent; pick a visible one."


def _figures(stats, names) -> str:
    parts = []
    if "hue" in names:
        parts.append("hue none" if stats.hue is None else f"hue {round(stats.hue) % 360} deg")
    if "saturation" in names:
        parts.append(f"saturation {round(stats.saturation)} %")
    if "lightness" in names:
        parts.append(f"lightness {round(stats.lightness)} %")
    return ", ".join(parts)


class ShiftToTargetDialog(OperationDialog):
    def __init__(self, operation, document=None, parent=None, *, preview=None, layers=None,
                 pick=None) -> None:
        self.readout = None
        super().__init__(operation, document, parent, preview=preview, layers=layers)
        self._pick = pick
        self._pick_grab = modal_pick.ModalPickGrab(self, self._finish_pick)
        self.use_current_button = QPushButton("Use Current")
        self.use_current_button.setAutoDefault(False)
        self.use_current_button.setToolTip(
            "Set the three targets to what the region measures now, a starting point to drag from."
        )
        self.use_current_button.setEnabled(document is not None)
        self.use_current_button.clicked.connect(self.use_current)
        self.pick_button = QPushButton("Pick Target from Image")
        self.pick_button.setAutoDefault(False)
        self.pick_status = QLabel()
        self.pick_status.setWordWrap(True)
        reason = ""
        if pick is None:
            reason = "Picking needs the live image."
        elif not modal_pick.picking_supported():
            reason = "Picking needs X11 (xcb)."
        self.pick_button.setEnabled(not reason)
        self.pick_button.setToolTip(reason or "Take the targets from a pixel of the active layer.")
        self.pick_status.setText(reason)
        self.pick_button.clicked.connect(self._start_pick)
        row = QHBoxLayout()
        row.addWidget(self.use_current_button)
        row.addWidget(self.pick_button)
        row.addWidget(self.pick_status, 1)
        self.readout = QLabel()
        self.readout.setWordWrap(True)
        self.layout().insertWidget(1, self.readout)
        self.layout().insertLayout(2, row)
        self._refresh_readout()

    def _settle(self) -> None:
        super()._settle()
        self._refresh_readout()

    def _renew_counts(self) -> None:
        """Measure again after the image moved: "Now" reads the image."""
        super()._renew_counts()
        self._refresh_readout()

    def _refresh_readout(self) -> None:
        if self.readout is None:
            return
        document = self._document
        if document is None:
            self.readout.setText(NO_DOCUMENT)
            return
        operation, values = self._operation, self._values
        refusal = operation.can_open(document)
        if not refusal.enabled:
            self.readout.setText(refusal.reason)
            return
        if samples_of(document).is_empty:
            self.readout.setText(NOTHING_TO_MEASURE_REASON)
            return
        solution = operation.solution(values, document)
        all_names = ("hue", "saturation", "lightness")
        ticked = tuple(name for match, name in TARGETS if values.get(match, False))
        lines = [f"Now: {_figures(solution.before, all_names)}"]
        if ticked:
            lines.append(f"After: {_figures(operation.after(values, document), ticked)}")
        lines.extend(operation.notes(values, document))
        self.readout.setText("\n".join(lines))

    def use_current(self) -> None:
        """Fill the three targets from the region's current figures, keeping
        the tick boxes as they are."""
        document = self._document
        if document is None:
            return
        stats = self._operation.solution(self._values, document).before
        held = {match: bool(self._values.get(match, False)) for match, _name in TARGETS}
        if stats.hue is not None:
            held["hue"] = round(stats.hue) % 360
        held["saturation"] = round(stats.saturation)
        held["lightness"] = round(stats.lightness)
        # One paired edit, not three field changes.
        self._apply_preset(held)

    def _start_pick(self) -> None:
        if self.pick_button.isEnabled():
            self.pick_status.setText(
                "Click a pixel with the colour to aim at, or press Esc."
                if self._pick_grab.start() else modal_pick.GRAB_FAILED
            )

    def _finish_pick(self, point) -> None:
        if point is None:
            self.pick_status.setText("Pick cancelled.")
            return
        rgba = self._pick(point)
        if rgba is None:
            self.pick_status.setText("Click a pixel in the image.")
            return
        self.take_colour(rgba)

    def take_colour(self, rgba) -> None:
        """Fill the targets from one colour: Saturation and Lightness ticked,
        Hue only when the colour has one."""
        targets = targets_from_colour(rgba)
        if targets is None:
            self.pick_status.setText(TRANSPARENT_PICK)
            return
        values = {
            "match_saturation": True, "saturation": targets["saturation"],
            "match_lightness": True, "lightness": targets["lightness"],
        }
        if targets["hue"] is not None:
            values.update(match_hue=True, hue=targets["hue"])
        else:
            # A grey's hue is arbitrary, and an older hue target is not the picked colour's.
            values["match_hue"] = False
        self._apply_preset(values)
        self.pick_status.setText("Targets set from the picked colour.")
