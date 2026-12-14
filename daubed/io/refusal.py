"""The one exception type a save raises when a document cannot be written in
the chosen format at all, as opposed to a write that failed.

A leaf module on purpose: `formats` imports every codec at module scope, so a
codec cannot import this from there. Each codec's own refusal subclasses both
this and its existing error, so a caller catching either still catches it.
"""


class SaveRefusal(Exception):
    """A save refused because of what the document is, before anything was
    written. The message is one sentence meant for a user, not a type name."""
