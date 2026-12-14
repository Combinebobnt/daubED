"""Whether something (an operation, a tool) can act on a document right now.

**Its own module rather than staying in `ops/base.py`.** The Eraser tool needs
the same shape `Operation.availability` already answers with, and `tools/`
importing from `ops/` would couple two packages that otherwise know nothing
about each other. `core/` is what both already depend on.

Re-exported from `ops/base.py` and `tools/base.py` as the same object, never a
copy: a second `Availability` would compare unequal to the first, and every
caller comparing one against the other would start answering a different
question, silently. A test pins the identity.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Availability:
    """Whether something can act on the given document right now.

    Present, named, and when disabled, saying why: the runtime generalisation
    of the menus' own `_add_unbuilt` convention.
    """

    enabled: bool
    reason: str = ""


__all__ = ["Availability"]
