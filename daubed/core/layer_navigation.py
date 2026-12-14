"""Deterministic layer targets shared by window commands and macro replay."""


def layer_target(document, which: str) -> int:
    """Return a layer index without wrapping or changing the document."""
    top = len(document.layers) - 1
    if which == "top":
        return top
    if which == "bottom":
        return 0
    if which == "above":
        return min(top, document.active_index + 1)
    if which == "below":
        return max(0, document.active_index - 1)
    raise ValueError(f"Unknown layer destination: {which}")
