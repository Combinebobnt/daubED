"""Adjustable hard dabs independent of the paint tools being compared.

The schema belongs to this test reference, not to Pencil's fixed one-pixel
contract or Brush's coverage path. The unchanged StrokeTool hard write supplies
the footprint, raw alpha replacement and selection blending these tests need.
This class is never registered as a shipped tool.
"""

from daubed.tools.base import ChoiceOption, IntOption
from daubed.tools.stroke import StrokeTool


class HardStrokeReference(StrokeTool):
    """An adjustable Size/Tip/Spacing schema over the shared hard write."""

    def options_schema(self) -> tuple[IntOption | ChoiceOption, ...]:
        return (
            IntOption(name="size", label="Size", minimum=1, maximum=65, default=1),
            ChoiceOption(
                name="tip",
                label="Tip",
                choices=(
                    ("round", "Round"),
                    ("full-round", "Full round"),
                    ("square", "Square"),
                ),
                default="round",
            ),
            IntOption(name="spacing", label="Spacing", minimum=1, maximum=64, default=1),
        )
