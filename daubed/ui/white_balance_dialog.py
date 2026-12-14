"""Generated White Balance fields plus a neutral picker for the live canvas."""

from PyQt5.QtWidgets import QHBoxLayout, QLabel, QPushButton

from daubed.ops.white_balance import neutral_values
from daubed.ui import modal_pick
from daubed.ui.operation_dialog import OperationDialog


class WhiteBalanceDialog(OperationDialog):
    def __init__(self, operation, document=None, parent=None, *, preview=None, layers=None,
                 pick=None) -> None:
        super().__init__(operation, document, parent, preview=preview, layers=layers)
        self._pick = pick
        self._pick_grab = modal_pick.ModalPickGrab(self, self._finish_pick)
        self.pick_button = QPushButton("Pick Neutral from Image")
        self.pick_button.setAutoDefault(False)
        self.pick_status = QLabel()
        self.pick_status.setWordWrap(True)
        reason = ""
        if pick is None:
            reason = "Picking needs the live image."
        elif not modal_pick.picking_supported():
            reason = "Picking needs X11 (xcb)."
        self.pick_button.setEnabled(not reason)
        self.pick_button.setToolTip(
            reason or "Pick a neutral midtone from the original active layer."
        )
        self.pick_status.setText(reason)
        self.pick_button.clicked.connect(self._start_pick)
        row = QHBoxLayout()
        row.addWidget(self.pick_button)
        row.addWidget(self.pick_status, 1)
        self.layout().insertLayout(1, row)

    def _start_pick(self) -> None:
        if self.pick_button.isEnabled():
            self.pick_status.setText(
                "Click a neutral midtone, or press Esc."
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
        try:
            values = neutral_values(rgba)
        except ValueError as refusal:
            self.pick_status.setText(str(refusal))
            return
        # This is a paired edit, not two independent field change signals.
        self._apply_preset(values)
        self.pick_status.setText("Neutral correction set.")
