"""Text tool: click, type on the canvas, and place the rendered result
before landing it.

**Live-parametric, and floating until an explicit commit**, the same shape
`tools/line.py` pioneered: nothing reaches the document until `commit`, every
intermediate state (each typed key, a drag, an options-strip edit) reaches
the display only as a floating preview, and `options_changed` re-renders that
preview from the current options rather than needing a second gesture.

**Owns its floating state rather than delegating to `MoveTool`.**
`main_window.paste()` selects Move and hands it the pasted block, which makes
Move the live tool; the options strip would then show Move's options, and
changing the font size while text is floating would do nothing. Live-
parametric requires Text itself to be the live tool.

**The wording is typed on the canvas, one `TextEdit` at a time.** A press
starts an empty placement that is typing: `wants_text_input` holds, so the
canvas claims printable and editing keys ahead of every shortcut and hands
each to `on_text_edit`, which edits the buffer, re-renders the block and
moves the caret. The caret and selection reach the display through
`ctx.show_text_caret`, as every in-progress state here does. This module
stays Qt-free: the buffer and its undo runs are `tools/text_edit.py`'s, the
caret positions `text_render.caret_stops`', measured with the same origins
the glyphs are drawn at, Align's shift added as the block's own offset is.

**Two modes while text floats: typing and placed.** Escape while typing
keeps the text and stops typing (`stop_typing`); placed text is the floating
block a drag or an arrow key moves, and a second Escape discards it. One
Escape throwing away a typed paragraph would be the costliest key here.
While typing, a press inside the text places the caret (a drag selects,
Shift extends, a double-click selects a word), so the block moves by a
handle on a stalk above the middle of its frame instead; placed, a press
anywhere in the frame drags it, and a double-click types into it again.

**Floating text wears a frame in both modes**, raised through
`ctx.show_handles` as four corner points and the four lines between them:
the text's box grown by `FRAME_PAD_PX` screen pixels a side, so a corner
square never sits on a letter and two corners never share a grab zone, even
round an empty placement. The pad band counts as inside the text, so a press
there never lands it.

**Dragging a corner sets the box's width, and the words wrap inside it**
(`text_render.wrap`), at the same font size; the height follows the lines,
so only the drag's horizontal motion counts. The opposite side stays put,
and a double-click on a corner gives the text its own width back. A wrap
only ever turns a space into a newline, so the wrapped text is as long as
the typed text and every caret index means the same in both: everything that
lays out or measures reads `_display_text`, and the buffer, liveness, word
selection and the Redo stash keep the typed text. The width belongs to this
placement alone, never an option, so the next click starts unboxed rather
than wrapping at an old width; a corner drag is not a Ctrl+Z step, as a move
is not. With a width set, Align lines the text up inside the box, and changing
it keeps the box still. A word wider than the box overflows it rather than
being split, and the frame keeps to the box.

**`is_live` means a visible character is typed.** Whitespace inks nothing,
so a placement holding only spaces, or nothing yet, has nothing a commit
could land. That stretch is `is_awaiting_input`: a focus loss leaves it alone
(clicking Bold before the first key must not end it), and since it holds
nothing, everything else that ends a tool's work ends it silently rather
than being refused. A fresh placement starts empty, never prefilled: a
prefill would paint old wording at every click.

**Ctrl+Z steps the typing back first** (`undo_step`), a coalesced run at a
time, and never reaches the document's history while a placement is up. A
step that would leave nothing visible is the whole placement going instead:
with text, through `discard_for_step_back`, so a Redo brings the block back;
with nothing typed, silently.

**Floating text keeps a status hint up through `ctx.show_hint`**, set on each
render and withdrawn in `_reset`. It warns when the paint value is fully
transparent, because the preview then draws nothing, and says what the
commit would do: under the effective Blend Overwrite (always, on an indexed
image) it writes that value and cuts holes; under Normal or a layer mode it
lands nothing at all.

**Blend decides how truecolour text lands, never Anti-alias**: one
`paint_composite` at the coverage, hard or anti-aliased, default Normal. A
hard opaque colour lands the colour verbatim either way, as before Blend
existed, and Overwrite at full coverage writes the colour itself, alpha
included, which is what keeps clear text cutting holes there. Outside
Overwrite a clear colour short-circuits before compositing: the composite
would zero the RGB stored under alpha-0 pixels and record a history item that
visibly does nothing. A feathered selection's fraction scales the coverage
in every mode, hard text included. An indexed image stipples and writes the
index, Blend greyed to Overwrite.

**Styled text is a stack of passes, built by `tools/text_style.py`.** The
outline takes the secondary colour and the fill the primary, the reverse of
Shapes, because the letters are the thing being drawn and the ring is
decoration on them. The shadow and the glow carry their own paint, a colour
on a truecolour image and a palette index on an indexed one, the other half
greyed (`option_state`); a transparent one drops its pass. Text with no
style on, or whose every style pass is clear, runs the unstyled path above
unchanged, byte for byte; the clear paint hints and the clear-colour early
return belong to that path alone, since styled text with a clear fill is
hollow (`HOLLOW_HINT`) rather than a hole cutter. The glyph render is
cached on its inputs (`_rendered`), so a colour or style edit while text
floats reruns only the passes. Letter spacing, underline and strikethrough
belong to that render rather than to a pass (`text_render.layout`), so the
rules are fill coverage and the outline rings them like a letter. A vertical
gradient fill is a style too, so it takes the styled path alone: each line
ramps over its own box from the primary to the end pair, its ramp-position
map rendered with the glyph (`text_render.layout`, only for a gradient) and
copied with the passes. Every pass
goes through one `symmetry_union` call, so mirror and tile copies share one
window. Indexed images stipple each pass through the one pattern and write
its index, a later pass winning; truecolour stacks the passes, applies a
feathered selection once to the result, and lands it through
`composite_source`, or `blend_through` under Overwrite. That route rounds
alpha to a byte where `paint_composite` does not, so a styled edge can sit
one unit from the unstyled one.

**The preview shows what lands only under a layer mode.** Under Normal and
Overwrite the block is the colour at coverage-scaled alpha; under Multiply
and the rest its inked pixels are the composite against the layer the text
will land on, since a Normal-looking preview of a Multiply is plainly wrong. The canvas
draws that block source-over a composite still holding the old pixel, so it
is exact only over an opaque backdrop or an empty one. What the preview
cannot show: under Overwrite a translucent colour previews blended while the
commit replaces, and a clear one previews as nothing while the commit cuts
holes (the hint says so); and the selection's clip, layers above, the
layer's own opacity and its mode are not applied.

**A press away from the floating block commits it and starts a new one from
that press**, `LineTool`'s own deliberate departure from "nothing lands
except on an explicit commit", for the same reason: placing text repeatedly
should not need a keyboard trip between every two placements. "Away" means
outside the frame and the block's rectangle, not off its ink (`_inside`),
and while typing off the move handle too.

**Mirror painting lands an exact mirror image: mirrored glyphs at the
mirrored place.** Anything less would leave a symmetric sprite asymmetric
the moment it gained a label. The coverage is rendered once and flipped into
place at each mirror image (`core.geometry.symmetry_union`), combined by
maximum, so copies overlapping near the line take the stronger coverage
rather than adding up. An indexed document stipples that through the mirror's
pattern lookup (`core.geometry.symmetry_pattern`), the one a mirror stroke
uses, so a pixel and its twin read one threshold and the dither is an exact
mirror too. What a press hit-tests stays the primary block alone: a press on
a copy lands the text and starts a new placement, rather than dragging the
copy away from the pointer as the anchor moves the other way. The toggles
are read from each event's context rather than latched, since nothing is
written before the commit, so floating text gains or loses its copies the
moment one changes.

**Tile painting repeats the word across the lattice like a shape**: the
coverage is kept whole on a tiled axis, so a word placed across the right
edge with wrap lands its tail at the left, and the union is stippled through
the full `PatternLattice` (`symmetry_pattern` again), so every tiled copy
dithers alike as a stroke's copies do. At the image size that lookup is the
identity on the canvas, so wrap alone changes no dither. With Copies across
or down set, each mirror image repeats only along its own run, the mirrored
way on a flipped axis; the lookup is the same lattice's, so the copies still
dither alike. On a large image the
floating text shows as with tiling off (`preview_symmetry`), dithered as it
will land, and every copy lands at the commit.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from daubed.core import text_render
from daubed.core.clipboard import PixelBlock
from daubed.core.geometry import (
    Point,
    Rect,
    Symmetry,
    preview_symmetry,
    symmetry_pattern,
    symmetry_source,
    symmetry_union,
)
from daubed.core.history import commands
from daubed.core.layer import BlendMode, PixelKind
from daubed.core.selection import clip_coverage, pack_mask
from daubed.core.stamp import blend_through, composite_source, stipple_mask
from daubed.tools import text_edit, text_style
from daubed.tools.base import (
    MOD_SHIFT,
    BoolOption,
    ChoiceOption,
    ColourOption,
    Handles,
    IndexOption,
    IntOption,
    Option,
    OptionState,
    Tool,
    ToolContext,
)
from daubed.tools.frame import HANDLE_RADIUS_PX
from daubed.tools.paint_blend import (
    OVERWRITE,
    blend_for_layer,
    blend_option_state,
    effective_blend,
    paint_composite,
)
from daubed.tools.paint_options import blend_option
from daubed.tools.text_style import Paint, StyledText, TextStyle

#: `cursor_at`'s answer over the box being typed into: a click there moves the
#: caret rather than starting a new placement.
TEXT_CURSOR = "text"
#: `cursor_at`'s answer over a frame corner: only its horizontal drag counts.
BOX_CURSOR = "resize-ew"

ALIGN_CHOICES = (
    ("left", "Left"),
    ("centre", "Centre"),
    ("right", "Right"),
)

SIZE_TIP = "Font size, in pixels."
RENDERING_CHOICES = (("hard", "Hard"), ("sharp", "Sharp"), ("smooth", "Smooth"))
RENDERING_TIP = (
    "How the glyph edges are drawn. Hard, the default, gives solid pixels "
    "with no partial edge, which is what sprite work wants. Smooth "
    "anti-aliases the edges for text on a truecolour image; on an indexed "
    "image it stipples through the same ordered pattern the Brush uses, "
    "rather than inventing a blended colour. Sharp anti-aliases with "
    "narrower edges: each letter starts on a whole pixel and its edge ramp "
    "is steeper. It draws one letter at a time, so a font's ligatures "
    "are dropped, and below 12 px it draws as Smooth."
)
LINE_SPACING_TIP = (
    "Extra pixels between lines, on top of the font's own. Negative pulls "
    "the lines together, for a font whose own gap is too large; they may overlap."
)
OUTLINE_TIP = "Ring the letters in the secondary colour."
OUTLINE_WIDTH_TIP = "How thick the outline is, in pixels."
OUTLINE_POSITION_TIP = (
    "Outside grows the outline around the letters, Inside draws it within "
    "them, Centre straddles their edge."
)
OUTLINE_CORNERS_TIP = (
    "Round follows the letter shapes (a 1 px outline skips the diagonal "
    "neighbours); Square keeps sharp corners and adds them."
)
SHADOW_TIP = "Cast a shadow from the letters (and their outline)."
SHADOW_X_TIP = "How far right the shadow sits, in pixels; negative is left."
SHADOW_Y_TIP = "How far down the shadow sits, in pixels; negative is up."
SHADOW_BLUR_TIP = (
    "Soften the shadow by this radius. On an indexed image a soft shadow "
    "stipples rather than inventing a blended colour."
)
SHADOW_OPACITY_TIP = "How strongly the shadow shows."
SHADOW_COLOUR_TIP = "The shadow's colour, on a truecolour image."
SHADOW_INDEX_TIP = (
    "The shadow's palette index, on an indexed image; a transparent entry draws no shadow."
)
GLOW_TIP = "Draw a soft halo around the letters (and their outline)."
GLOW_SPREAD_TIP = "Grow the halo's solid core by this many pixels before softening it."
GLOW_RADIUS_TIP = (
    "How far the halo fades out, in pixels. On an indexed image it stipples "
    "rather than inventing a blended colour."
)
GLOW_OPACITY_TIP = "How strongly the halo shows."
GLOW_COLOUR_TIP = "The halo's colour, on a truecolour image."
GLOW_INDEX_TIP = "The halo's palette index, on an indexed image; a transparent entry draws no halo."
FILL_TIP = (
    "Solid fills the letters with the primary colour. Vertical gradient runs "
    "each line from the primary at its top to the end colour at its bottom."
)
FILL_END_COLOUR_TIP = "The gradient's bottom colour, on a truecolour image."
FILL_END_INDEX_TIP = (
    "The gradient's bottom palette index, on an indexed image: rows take the "
    "indices between the primary and this one, so a palette ramp gives bands."
)
UNDERLINE_TIP = "Underline each line, in the text's own colour; an outline rings it too."
LETTER_SPACING_TIP = (
    "Extra pixels between letters; negative pulls them together. Spaced "
    "letters drop the font's pair kerning."
)
STRIKETHROUGH_TIP = "Strike a line through each line of text, in the text's own colour."
FAMILY_TIP = "The font family. Default is the built-in font."
BOLD_TIP = "Use the family's bold face. No effect on a family with no bold file."
ITALIC_TIP = "Use the family's italic face. No effect on a family with no italic file."
ALIGN_TIP = (
    "Where the text sits against the click: its left edge, centre or right "
    "edge is at the click, so centred or right-aligned text grows the right "
    "way. Lines of multi-line text line up on each other the same way."
)
#: Why a style's colour or index option is greyed, by which half applies.
STYLE_INDEX_UNAVAILABLE_REASON = (
    "This image is truecolour: the style uses the colour option instead."
)
STYLE_COLOUR_UNAVAILABLE_REASON = (
    "This image is indexed: the style uses the palette-index option instead."
)
#: The colour half of each style's pair, and the index half.
_STYLE_COLOUR_OPTIONS = ("fill_end_colour", "shadow_colour", "glow_colour")
_STYLE_INDEX_OPTIONS = ("fill_end_index", "shadow_index", "glow_index")

#: The standing status line while text is being typed. Enter types a new
#: line there, so the place key is Ctrl+Return (`edit-place-text`).
TYPING_HINT = "Type to edit. Ctrl+Return places it, Esc stops typing."
#: The standing status line while placed text floats. Commit keys first:
#: at the default window width only the opening clause is sure to show.
FLOATING_HINT = "Enter or Finish places it, Esc discards, double-click to edit."
#: The same while the paint value is fully transparent, which the preview
#: cannot show: it draws nothing, while landing writes that value.
TRANSPARENT_HINT = "Transparent paint: this cuts holes. Enter or Finish places it."
#: `TRANSPARENT_HINT` while typing, where Enter types a new line.
TRANSPARENT_TYPING_HINT = "Transparent paint: this cuts holes. Ctrl+Return places it."
#: Outside Overwrite a truecolour layer composites over, so alpha 0 lands nothing.
#: As short as the holes line, whose first clause fits the default window.
TRANSPARENT_NO_INK_HINT = "Transparent paint: this places nothing. Esc discards it."
#: `TRANSPARENT_NO_INK_HINT` while typing, where the first Esc only stops typing.
TRANSPARENT_NO_INK_TYPING_HINT = "Transparent paint: this places nothing. Esc stops typing."
#: Styled text whose fill is fully transparent: the letters stay the layer's own.
HOLLOW_HINT = "Transparent fill: the styles draw hollow letters."
#: Screen pixels the frame stands off the text's box on every side: a handle's
#: half width, so a corner square never sits on ink.
FRAME_PAD_PX = HANDLE_RADIUS_PX
#: Screen pixels from the frame's top edge up to the move handle, on a stalk
#: from the edge's middle, so its grab zone stays clear of the corners'.
MOVE_STALK_PX = 16.0


def _screen_px(px: float, ctx: ToolContext) -> int:
    """`px` screen pixels as whole image pixels at the view's scale, at least 1."""
    return max(1, math.ceil(px / max(ctx.scale, 1e-6)))


def _copied_coverage(arrays: tuple, rect: Rect, size, symmetry: Symmetry):
    """`arrays` (a coverage, or each pass of a styled block), placed at
    `rect`, cropped to what some copy lands on and each combined with its
    mirror images and lattice translates by maximum: `(window, arrays,
    copies)`, `copies` each copy's rect primary first (the window alone when
    they were folded), or None when none reaches the document. With no
    symmetry on that is `rect` clipped to the document and the arrays cropped
    to it, as before mirroring existed. One call for every pass, so they all
    share one window and one set of copies."""
    window = symmetry_source(rect, size, symmetry)
    if window.is_empty:
        return None
    local = window.translated(-rect.x, -rect.y).slices()
    cropped = tuple(array[local] for array in arrays)
    if not symmetry.active:
        return window, cropped, (window,)
    union = symmetry_union(window, cropped, size, symmetry)
    if union is None:
        return None
    return union.window, tuple(union.arrays), union.rects


def _opaque_indices(indices: np.ndarray, alphas) -> np.ndarray:
    """Where a per-pixel index map (a gradient fill's) names a palette entry
    that is not fully transparent. A ramp through a clear entry leaves those
    pixels unwritten, as a truecolour gradient composites alpha 0 to nothing."""
    return np.asarray(alphas)[indices] != 0


def _fraction(coverage: np.ndarray) -> np.ndarray:
    """A uint8 pass coverage as the 0..1 float32 the stipple and selection
    clip read, the same values the glyph render hands the unstyled path."""
    return coverage.astype(np.float32) / np.float32(255.0)


def _outline_options() -> tuple[Option, ...]:
    """The Outline group: its switch in the strip, the rest behind "…"."""
    defaults = text_style.OPTION_DEFAULTS
    low, high = text_style.OUTLINE_WIDTH_RANGE
    return (
        BoolOption(
            name="outline",
            label="Outline",
            default=defaults["outline"],
            tip=OUTLINE_TIP,
            group="outline",
        ),
        IntOption(
            name="outline_width",
            label="Outline width",
            minimum=low,
            maximum=high,
            default=defaults["outline_width"],
            suffix=" px",
            tip=OUTLINE_WIDTH_TIP,
            group="outline",
        ),
        ChoiceOption(
            name="outline_position",
            label="Outline position",
            choices=text_style.POSITION_CHOICES,
            default=defaults["outline_position"],
            tip=OUTLINE_POSITION_TIP,
            group="outline",
        ),
        ChoiceOption(
            name="outline_corners",
            label="Outline corners",
            choices=text_style.CORNERS_CHOICES,
            default=defaults["outline_corners"],
            tip=OUTLINE_CORNERS_TIP,
            group="outline",
        ),
    )


def _percent(name: str, label: str, tip: str, group: str) -> IntOption:
    low, high = text_style.OPACITY_RANGE
    return IntOption(
        name=name,
        label=label,
        minimum=low,
        maximum=high,
        default=text_style.OPTION_DEFAULTS[name],
        suffix=" %",
        tip=tip,
        group=group,
    )


def _pixels(name: str, label: str, limits, tip: str, group: str) -> IntOption:
    low, high = limits
    return IntOption(
        name=name,
        label=label,
        minimum=low,
        maximum=high,
        default=text_style.OPTION_DEFAULTS[name],
        suffix=" px",
        tip=tip,
        group=group,
    )


def _paint_pair(prefix: str, colour_tip: str, index_tip: str) -> tuple[Option, ...]:
    """A style's colour (truecolour) and palette index (indexed); `option_state`
    greys whichever does not apply."""
    defaults = text_style.OPTION_DEFAULTS
    return (
        ColourOption(
            name=f"{prefix}_colour",
            label=f"{prefix.capitalize()} colour",
            default=defaults[f"{prefix}_colour"],
            tip=colour_tip,
            group=prefix,
        ),
        IndexOption(
            name=f"{prefix}_index",
            label=f"{prefix.capitalize()} index",
            minimum=0,
            maximum=255,
            default=defaults[f"{prefix}_index"],
            tip=index_tip,
            group=prefix,
        ),
    )


def _shadow_options() -> tuple[Option, ...]:
    """The Shadow group: its switch in the strip, the rest behind "…"."""
    offsets = text_style.SHADOW_OFFSET_RANGE
    return (
        BoolOption(
            name="shadow",
            label="Shadow",
            default=text_style.OPTION_DEFAULTS["shadow"],
            tip=SHADOW_TIP,
            group="shadow",
        ),
        _pixels("shadow_x", "Shadow X", offsets, SHADOW_X_TIP, "shadow"),
        _pixels("shadow_y", "Shadow Y", offsets, SHADOW_Y_TIP, "shadow"),
        _pixels(
            "shadow_blur", "Shadow blur", text_style.SHADOW_BLUR_RANGE, SHADOW_BLUR_TIP, "shadow"
        ),
        _percent("shadow_opacity", "Shadow opacity", SHADOW_OPACITY_TIP, "shadow"),
        *_paint_pair("shadow", SHADOW_COLOUR_TIP, SHADOW_INDEX_TIP),
    )


def _glow_options() -> tuple[Option, ...]:
    """The Glow group: its switch in the strip, the rest behind "…"."""
    return (
        BoolOption(
            name="glow",
            label="Glow",
            default=text_style.OPTION_DEFAULTS["glow"],
            tip=GLOW_TIP,
            group="glow",
        ),
        _pixels(
            "glow_spread", "Glow spread", text_style.GLOW_SPREAD_RANGE, GLOW_SPREAD_TIP, "glow"
        ),
        _pixels(
            "glow_radius", "Glow radius", text_style.GLOW_RADIUS_RANGE, GLOW_RADIUS_TIP, "glow"
        ),
        _percent("glow_opacity", "Glow opacity", GLOW_OPACITY_TIP, "glow"),
        *_paint_pair("glow", GLOW_COLOUR_TIP, GLOW_INDEX_TIP),
    )


def _fill_options() -> tuple[Option, ...]:
    """The Fill group: its combo in the strip, the gradient's end behind "…"."""
    defaults = text_style.OPTION_DEFAULTS
    return (
        ChoiceOption(
            name="fill",
            label="Fill",
            choices=text_style.FILL_CHOICES,
            default=defaults["fill"],
            tip=FILL_TIP,
            group="fill",
        ),
        ColourOption(
            name="fill_end_colour",
            label="End colour",
            default=defaults["fill_end_colour"],
            tip=FILL_END_COLOUR_TIP,
            group="fill",
        ),
        IndexOption(
            name="fill_end_index",
            label="End index",
            minimum=0,
            maximum=255,
            default=defaults["fill_end_index"],
            tip=FILL_END_INDEX_TIP,
            group="fill",
        ),
    )


def _format_options() -> tuple[Option, ...]:
    """The format group: Underline in the strip, the rest behind "…"."""
    low, high = text_render.LETTER_SPACING_RANGE
    return (
        BoolOption(
            name="underline",
            label="Underline",
            default=False,
            tip=UNDERLINE_TIP,
            group="format",
        ),
        IntOption(
            name="letter_spacing",
            label="Letter spacing",
            minimum=low,
            maximum=high,
            default=0,
            suffix=" px",
            tip=LETTER_SPACING_TIP,
            group="format",
        ),
        BoolOption(
            name="strikethrough",
            label="Strikethrough",
            default=False,
            tip=STRIKETHROUGH_TIP,
            group="format",
        ),
    )


@dataclass(frozen=True)
class _DiscardedText:
    """What a Ctrl+Z with nothing smaller left to revert throws away: the
    whole floating block, kept so a Redo can bring it back."""

    text: str
    anchor: tuple[int, int]
    layer_uid: int
    #: Whether it was being typed, and where its caret was, so the Redo puts
    #: back the same mode it took away.
    typing: bool = False
    caret: int = 0
    #: Its set width as `(left, width)`, None when it had its own.
    box: tuple[int, int] | None = None


class TextTool(Tool):
    """Click, type on the canvas, place it, land it."""

    name = "text"
    title = "Text"

    def __init__(self) -> None:
        super().__init__()
        #: Where the document was clicked: the placement exists from the press
        #: until it lands or goes, typed into or not.
        self._anchor: tuple[int, int] | None = None
        #: The wording, its caret, selection and typing steps. None with no
        #: placement up.
        self._buffer: text_edit.TextBuffer | None = None
        #: Whether keys are being typed into the placement (typing mode)
        #: rather than it floating as a block to move (placed mode).
        self._typing = False
        self._coverage: np.ndarray | None = None
        self._offset: Point | None = None
        self._layer_uid: int | None = None
        self._drag_from: tuple[int, int] | None = None
        #: What the held press does as the pointer moves: "move" drags the
        #: block, "select" extends the selection, "box" sets the width from a
        #: corner; None between presses.
        self._drag_mode: str | None = None
        #: The box's set width as `(left, width)` in image pixels, or None
        #: while the text takes its own. `_anchor` stays Align's reference
        #: point, re-derived from the box whenever the box or Align changes.
        self._box: tuple[int, int] | None = None
        #: A corner drag's `(side, grab, left, right, press x)`: which side,
        #: the pointer's offset from that side's box edge, the box's edges at
        #: the press (the other side's staying pinned), and the press column
        #: until the pointer first leaves it, None after.
        self._box_drag: tuple[str, int, int, int, int | None] | None = None
        #: `(inputs, wrapped text)` of the last wrap.
        self._wrap_cache: tuple | None = None
        self._stashed: _DiscardedText | None = None
        #: The glyph's gradient ramp-position map (`text_style.ramp_positions`),
        #: or None while the fill is solid.
        self._ramp: np.ndarray | None = None
        #: The wording styled, or None while unstyled.
        self._styled: StyledText | None = None
        #: `(inputs, (coverage, offset))` of the last glyph render, so a style
        #: or colour edit reruns only the passes.
        self._fill_cache: tuple | None = None
        #: `(inputs, (caret lines, Align's shift))` of the last caret measure.
        self._stops_cache: tuple | None = None
        #: The view scale the frame and move handle were last placed for:
        #: their distances from the text are in screen pixels, so a zoom moves them.
        self._handle_scale: float | None = None

    def options_schema(self) -> tuple[Option, ...]:
        choices = tuple(
            (name, name or "Default") for name in text_render.families()
        )
        return (
            ChoiceOption(name="family", label="Font", choices=choices, default="", tip=FAMILY_TIP),
            BoolOption(name="bold", label="Bold", default=False, tip=BOLD_TIP),
            BoolOption(name="italic", label="Italic", default=False, tip=ITALIC_TIP),
            IntOption(
                name="size",
                label="Size",
                minimum=4,
                maximum=512,
                default=16,
                suffix=" px",
                tip=SIZE_TIP,
            ),
            ChoiceOption(
                name="rendering",
                label="Rendering",
                choices=RENDERING_CHOICES,
                default="hard",
                tip=RENDERING_TIP,
            ),
            blend_option(strokes=False),
            IntOption(
                name="line_spacing",
                label="Line spacing",
                minimum=-16,
                maximum=64,
                default=0,
                suffix=" px",
                tip=LINE_SPACING_TIP,
            ),
            ChoiceOption(
                name="align", label="Align", choices=ALIGN_CHOICES, default="left", tip=ALIGN_TIP
            ),
            *_fill_options(),
            *_outline_options(),
            *_shadow_options(),
            *_glow_options(),
            *_format_options(),
        )

    def option_state(self, name: str, document=None) -> OptionState:
        """Blend greys to Overwrite on an indexed document, as the Brush's
        does; each style's colour greys on an indexed document and its index
        on a truecolour one, still showing what is stored. With no document
        neither half of a pair is wrong yet."""
        if name == "blend":
            return blend_option_state(self, document)
        if document is not None:
            indexed = document.palette is not None
            if name in _STYLE_COLOUR_OPTIONS and indexed:
                return OptionState(
                    False, self.option(name), reason=STYLE_COLOUR_UNAVAILABLE_REASON
                )
            if name in _STYLE_INDEX_OPTIONS and not indexed:
                return OptionState(False, self.option(name), reason=STYLE_INDEX_UNAVAILABLE_REASON)
        return super().option_state(name, document)

    def _style(self, name: str) -> bool:
        """Bold or Italic as the render uses it: the stored value, and off
        when the family has no such file.

        Derived here; the strip shows the stored value. Passing that straight
        to `face_for` would change output: a family with a bold file and no
        italic one, both ticked, finds no bold italic and falls back to the
        plain upright face, losing the bold.
        """
        family = self.option("family")
        available = (
            text_render.has_bold(family)
            if name == "bold"
            else text_render.has_italic(family)
        )
        return bool(self.option(name)) and available

    @property
    def _text(self) -> str:
        return "" if self._buffer is None else self._buffer.text

    @property
    def is_live(self) -> bool:
        # Sized, so an empty render can never light Finish over nothing;
        # whitespace renders a sized block of no ink, so it is asked too.
        return (
            self._anchor is not None
            and self._coverage is not None
            and self._coverage.size > 0
            and bool(self._text.strip())
        )

    @property
    def is_awaiting_input(self) -> bool:
        return self._anchor is not None and not self.is_live

    @property
    def wants_text_input(self) -> bool:
        return self._typing and self._anchor is not None

    # ------------------------------------------------------------------
    # Pointer handling
    # ------------------------------------------------------------------

    def on_press(self, ctx: ToolContext, x: int, y: int, modifiers=0) -> None:
        self._drag_mode = None
        if self._anchor is not None:
            side = self._corner_at(ctx, x, y)
            if side is not None:
                # Unboxed, from the lines alone: a glow, a shadow or a left
                # overhang widens the frame, and seeding the box from that
                # would shift the text the moment the drag starts.
                box = self._text_box() if self._box is not None else self._line_box()
                edge = box.x if side == "left" else box.right
                self._drag_mode = "box"
                self._box_drag = (side, x - edge, box.x, box.right, x)
                return
            if self._typing and self._on_handle(ctx, x, y):
                self._drag_mode, self._drag_from = "move", (x, y)
                return
            if self._typing and self._inside(ctx, x, y):
                self._buffer.set_caret(
                    self._index_at(ctx, x, y), extend=bool(modifiers & MOD_SHIFT)
                )
                self._drag_mode = "select"
                self._show_caret(ctx)
                return
            if not self._typing and self._inside(ctx, x, y):
                self._drag_mode, self._drag_from = "move", (x, y)
                return
            # Away from the text: land whatever is in hand (nothing, for an
            # empty placement) and start fresh from this press.
            self.commit(ctx)

        if not ctx.check_paint():
            return
        # A new placement supersedes a discarded block: a Redo bringing it back
        # would replace whatever is typed here.
        self._stashed = None
        self._anchor = (x, y)
        self._box = None
        self._layer_uid = ctx.layer.uid
        self._buffer = text_edit.TextBuffer()
        self._typing = True
        self._render(ctx)

    def on_move(self, ctx: ToolContext, x: int, y: int, modifiers=0) -> None:
        if self._anchor is None:
            return
        if self._drag_mode == "select":
            self._buffer.set_caret(self._index_at(ctx, x, y), extend=True)
            self._show_caret(ctx)
            return
        if self._drag_mode == "box":
            self._drag_box(ctx, x)
            return
        if self._drag_mode != "move" or self._drag_from is None:
            return
        dx, dy = x - self._drag_from[0], y - self._drag_from[1]
        self._move_by(dx, dy)
        self._drag_from = (x, y)
        self._preview(ctx)
        self._show_caret(ctx)

    def _drag_box(self, ctx: ToolContext, x: int) -> None:
        """A corner drag at pointer column `x`: the dragged side follows the
        pointer less its grab offset, the other side stays where the press
        found it, and the box is never narrower than a pixel. Nothing is set
        until the pointer first leaves the press column, so a plain click on
        a corner pins no width."""
        side, grab, left, right, press_x = self._box_drag
        if press_x is not None:
            if x == press_x:
                return
            self._box_drag = (side, grab, left, right, None)
        if side == "right":
            self._box = (left, max(1, x - grab - left))
        else:
            new_left = min(x - grab, right - 1)
            self._box = (new_left, right - new_left)
        self._align_to_box()
        self._render(ctx)

    def _align_to_box(self) -> None:
        """Put Align's reference point where the set box says: its left edge,
        middle or right edge, so the lines sit left, centred or right in it.
        Nothing with no width set, where the reference point is the click."""
        if self._box is None or self._anchor is None:
            return
        left, width = self._box
        share = text_render.align_share(self.option("align"))
        self._anchor = (left + math.floor(width * share), self._anchor[1])

    def _move_by(self, dx: int, dy: int) -> None:
        """Move the placement, its reference point and any set box together."""
        self._anchor = (self._anchor[0] + dx, self._anchor[1] + dy)
        if self._box is not None:
            self._box = (self._box[0] + dx, self._box[1])

    def on_release(self, ctx: ToolContext, x: int, y: int, modifiers=0) -> None:
        self._drag_from = None
        self._drag_mode = None
        self._box_drag = None

    def on_hover(self, ctx: ToolContext, x: int, y: int) -> None:
        # The frame's pad and the handle's stalk are in screen pixels, so a zoom moves them.
        if self._anchor is not None and ctx.scale != self._handle_scale:
            self._show_caret(ctx)

    def nudge(self, ctx: ToolContext, dx: int, dy: int) -> bool:
        if self._anchor is None:
            return False
        self._move_by(dx, dy)
        if self._coverage is not None:
            self._preview(ctx)
        self._show_caret(ctx)
        return True

    def cursor_at(self, ctx: ToolContext, x: int, y: int) -> str | None:
        if self._corner_at(ctx, x, y) is not None:
            return BOX_CURSOR
        if self._typing and self._on_handle(ctx, x, y):
            return "move"
        if self._inside(ctx, x, y):
            return TEXT_CURSOR if self._typing else "move"
        return None

    # ------------------------------------------------------------------
    # Typing
    # ------------------------------------------------------------------

    def on_text_edit(self, ctx: ToolContext, edit: text_edit.TextEdit) -> bool:
        """One typed key, translated by the canvas. Taken whenever typing,
        whether or not it changed anything (an arrow at the text's end), so
        the canvas never lets a claimed key fall through to a shortcut.

        Copy and Cut hand the selection to `ctx.copy_text`; a vertical move
        and Home/End are resolved here against the laid-out caret positions,
        which only the tool can measure and which a wrap breaks differently
        from the typed newlines.
        """
        if not self.wants_text_input:
            return False
        buffer = self._buffer
        if edit.kind in (text_edit.COPY, text_edit.CUT) and buffer.selected_text():
            ctx.copy_text(buffer.selected_text())
        before = buffer.text
        if edit.kind == text_edit.MOVE and edit.unit in (text_edit.VERTICAL, text_edit.LINE):
            lines, _ = self._stops(self._display_text())
            if edit.unit == text_edit.VERTICAL:
                target = text_edit.vertical_target(lines, buffer.caret, edit.direction)
            else:
                target = text_edit.line_edge(lines, buffer.caret, edit.direction)
            buffer.set_caret(target, extend=edit.extend)
        else:
            buffer.apply(edit)
        if buffer.text != before:
            self._render(ctx)
        else:
            self._show_caret(ctx)
        return True

    def stop_typing(self, ctx: ToolContext) -> bool:
        """The first Escape on typed text: keep it floating, placed, and stop
        taking keys. Declines with nothing visible typed, which the same
        Escape then cancels outright: there is nothing to keep."""
        if not self.wants_text_input or not self.is_live:
            return False
        self._typing = False
        self._drag_mode = None
        self._show_caret(ctx)
        ctx.show_hint(self._hint(ctx))
        return True

    def on_double_click(self, ctx: ToolContext, x: int, y: int, modifiers=0) -> bool:
        """While typing, a double-click in the text selects the word under
        it; on placed text it types into the text again, the caret at the
        click. On a frame corner, in either mode, it gives the text its own
        width back. Anywhere else, or with nothing up, it is not this tool's."""
        if self._anchor is None:
            return False
        if self._corner_at(ctx, x, y) is not None:
            if self._box is not None:
                self._box = None
                self._render(ctx)
            return True
        if self._typing:
            if not self._inside(ctx, x, y):
                return False
            start, end = text_edit.word_at(self._text, self._index_at(ctx, x, y))
            self._buffer.select(start, end)
            self._show_caret(ctx)
            return True
        if not self.is_live or not self._inside(ctx, x, y):
            return False
        self._typing = True
        self._buffer.set_caret(self._index_at(ctx, x, y))
        self._show_caret(ctx)
        ctx.show_hint(self._hint(ctx))
        return True

    def _stops(self, text: str) -> tuple[tuple, int]:
        """`text`'s caret lines (`text_render.caret_stops`) and Align's shift,
        in the current options, cached like the glyph render. The lines are
        relative to the pen origin, which sits `shift` left of the anchor."""
        key = (
            text,
            self.option("family"),
            self._style("bold"),
            self._style("italic"),
            int(self.option("size")),
            int(self.option("line_spacing")),
            self.option("align"),
            int(self.option("letter_spacing")),
        )
        if self._stops_cache is not None and self._stops_cache[0] == key:
            return self._stops_cache[1]
        face = text_render.face_for(key[1], bold=key[2], italic=key[3])
        lines = text_render.caret_stops(
            text, face, key[4], line_spacing=key[5], align=key[6], letter_spacing=key[7]
        )
        shift = text_render.anchor_shift(text, face, key[4], align=key[6], letter_spacing=key[7])
        self._stops_cache = (key, (lines, shift))
        return lines, shift

    def _display_text(self) -> str:
        """The typed text as it is laid out: wrapped to the box's width when
        one is set, else as typed. The same length either way, so a caret
        index into one is an index into the other. Cached on its inputs."""
        text = self._text
        if self._box is None or " " not in text:
            return text
        key = (
            text,
            self.option("family"),
            self._style("bold"),
            self._style("italic"),
            int(self.option("size")),
            int(self.option("letter_spacing")),
            self._box[1],
        )
        if self._wrap_cache is not None and self._wrap_cache[0] == key:
            return self._wrap_cache[1]
        face = text_render.face_for(key[1], bold=key[2], italic=key[3])
        wrapped = text_render.wrap(text, face, key[4], key[6], letter_spacing=key[5])
        self._wrap_cache = (key, wrapped)
        return wrapped

    def _pen_origin(self) -> tuple[int, int]:
        """The image position the caret lines are measured from."""
        _, shift = self._stops(self._display_text())
        return self._anchor[0] - shift, self._anchor[1]

    def _index_at(self, ctx: ToolContext, x: int, y: int) -> int:
        """The caret index nearest a press, at the pointer's exact position
        where the context has it (a caret goes between letters, and a whole
        pixel is a letter's width at small sizes)."""
        if ctx.pointer is not None:
            px, py = ctx.pointer.x, ctx.pointer.y
        else:
            px, py = x + 0.5, y + 0.5
        lines, _ = self._stops(self._display_text())
        pen_x, pen_y = self._pen_origin()
        return text_edit.index_at(lines, px - pen_x, py - pen_y)

    def _line_box(self) -> Rect:
        """Every caret line's extent in image pixels, an empty line a pixel
        wide: the lines' own box, before a style or an overhang widens it."""
        lines, _ = self._stops(self._display_text())
        pen_x, pen_y = self._pen_origin()
        left = math.floor(pen_x + min(min(line.xs) for line in lines))
        right = math.ceil(pen_x + max(max(line.xs) for line in lines))
        top = pen_y + min(line.top for line in lines)
        bottom = pen_y + max(line.top + line.height for line in lines)
        return Rect(left, top, max(1, right - left), max(1, bottom - top))

    def _text_box(self) -> Rect | None:
        """The text's box in image pixels. Its height is every caret line's
        extent grown by the block's own rect, which a style or a glyph's
        overhang can push past the lines. Its width is the same with no width
        set (an empty line a pixel wide), and the set box's otherwise, which
        an overlong word's ink passes. None with no placement up."""
        if self._anchor is None:
            return None
        box = self._line_box()
        block = self._block_rect()
        if block is not None:
            box = box.union(block)
        if self._box is not None:
            box = Rect(self._box[0], box.y, self._box[1], box.h)
        return box

    def _frame(self, ctx: ToolContext) -> Rect | None:
        """The text's box grown by `FRAME_PAD_PX` screen pixels a side: what
        the frame outlines, its corners on the outer pixel edges. None with no
        placement up."""
        box = self._text_box()
        if box is None:
            return None
        pad = _screen_px(FRAME_PAD_PX, ctx)
        return Rect(box.x - pad, box.y - pad, box.w + 2 * pad, box.h + 2 * pad)

    @staticmethod
    def _corners(frame: Rect) -> tuple[tuple[int, int], ...]:
        """The frame's corner points, clockwise from the top left."""
        return (
            (frame.x, frame.y),
            (frame.right, frame.y),
            (frame.right, frame.bottom),
            (frame.x, frame.bottom),
        )

    def _inside(self, ctx: ToolContext, x: int, y: int) -> bool:
        """Whether (x, y) is inside the floating text: its frame, pad band
        included, or the block's rectangle, should any of it reach past the
        frame. Gaps and counters count, unlike a lassoed piece's
        hole: the space inside an "o" reads as part of the word, and a
        double-click aimed there must not have its first press land the text.
        A press on a mirror or tile copy is a press off it."""
        frame = self._frame(ctx)
        if frame is None:
            return False
        return frame.contains(Point(x, y)) or self._hits_block(ctx, x, y)

    def _corner_at(self, ctx: ToolContext, x: int, y: int) -> str | None:
        """Which side's frame corner (x, y) is on, "left" or "right", within
        the move handle's screen-sized reach; None off every corner."""
        frame = self._frame(ctx)
        if frame is None:
            return None
        reach = HANDLE_RADIUS_PX / max(ctx.scale, 1e-6)
        for cx, cy in self._corners(frame):
            if abs(x - cx) <= reach and abs(y - cy) <= reach:
                return "left" if cx == frame.x else "right"
        return None

    def _handle_point(self, ctx: ToolContext) -> tuple[int, int] | None:
        """Where the move handle sits: a fixed screen distance above the
        middle of the frame's top edge, clear of the corners at any zoom."""
        frame = self._frame(ctx)
        if frame is None:
            return None
        return frame.x + frame.w // 2, frame.y - _screen_px(MOVE_STALK_PX, ctx)

    def _on_handle(self, ctx: ToolContext, x: int, y: int) -> bool:
        """Whether (x, y) is on the move handle, hit-tested as Gradient's are:
        a screen-sized reach, so it is grabbable at any zoom."""
        point = self._handle_point(ctx)
        if point is None:
            return False
        reach = HANDLE_RADIUS_PX / max(ctx.scale, 1e-6)
        return abs(x - point[0]) <= reach and abs(y - point[1]) <= reach

    def _chrome(self, ctx: ToolContext) -> Handles:
        """The frame's corners and edges, led while typing by the move handle
        and its stalk (first, so `points[0]` is the handle there)."""
        frame = self._frame(ctx)
        corners = self._corners(frame)
        edges = tuple((corners[i], corners[(i + 1) % 4]) for i in range(4))
        if not self._typing:
            return Handles(points=corners, leashes=edges)
        handle = self._handle_point(ctx)
        stalk = (handle, (handle[0], frame.y))
        return Handles(points=(handle, *corners), leashes=(stalk, *edges))

    def _show_caret(self, ctx: ToolContext) -> None:
        """Raise the frame while text floats, and the caret, the selection
        and the move handle while typing; take each down otherwise. On the
        primary block alone: a mirror or tile copy is not where the keys go."""
        if self._anchor is None:
            ctx.show_text_caret(None)
            ctx.show_handles(None)
            self._handle_scale = None
            return
        ctx.show_handles(self._chrome(ctx))
        self._handle_scale = ctx.scale
        if not self.wants_text_input:
            ctx.show_text_caret(None)
            return
        buffer = self._buffer
        lines, _ = self._stops(self._display_text())
        pen_x, pen_y = self._pen_origin()
        x, top, height = text_edit.caret_box(lines, buffer.caret)
        span = buffer.selection()
        boxes = () if span is None else text_edit.selection_boxes(lines, *span)
        ctx.show_text_caret(
            text_edit.TextCaret(
                pen_x + x,
                pen_y + top,
                height,
                tuple((pen_x + bx, pen_y + by, bw, bh) for bx, by, bw, bh in boxes),
            )
        )

    # ------------------------------------------------------------------
    # The live preview
    # ------------------------------------------------------------------

    def options_changed(self, ctx: ToolContext) -> None:
        # Any placement, typed into or not: an empty one's caret is the size's height.
        if self._anchor is not None:
            self._align_to_box()
            self._render(ctx)

    def symmetry_changed(self, ctx: ToolContext) -> None:
        """Floating text gains or loses its copies at once; the
        coverage itself is unchanged, so nothing is rendered again."""
        if self.is_live:
            self._preview(ctx)

    def _render(self, ctx: ToolContext) -> None:
        if self._text:
            self._coverage, self._offset, self._ramp = self._glyph(ctx, self._display_text())
            self._styled = self._styled_for(ctx, self._coverage, self._offset, self._ramp)
        else:
            self._coverage = self._offset = self._ramp = self._styled = None
        self._preview(ctx)
        self._show_caret(ctx)
        ctx.show_hint(self._hint(ctx))

    def _styled_for(self, ctx: ToolContext, coverage, offset, ramp=None) -> StyledText | None:
        """`coverage` styled in the current options and colours, or None when
        no style survives: the fill is the primary, the outline the secondary.
        `ramp` is the glyph's ramp-position map, which a gradient fill needs.
        """
        if coverage is None or coverage.size == 0 or offset is None:
            return None
        document = ctx.document
        if document.kind is PixelKind.INDEX8:
            alphas = document.palette.alphas
            fill = Paint.index(ctx.palette_index, alphas)
            outline = Paint.index(ctx.secondary_index, alphas)
        else:
            alphas = None
            fill = Paint.rgba(ctx.primary_color)
            outline = Paint.rgba(ctx.secondary_color)
        style = TextStyle.from_options(
            self.option, fill=fill, outline=outline, palette_alphas=alphas
        )
        if not (style.outline or style.shadow or style.glow or style.gradient):
            return None
        return text_style.style(coverage, offset, style, ramp)

    def _hint(self, ctx: ToolContext) -> str:
        """The standing line for floating text in the current paint value,
        worded for typing while keys are being typed (Enter types a line
        there, so the place key it names is Ctrl+Return)."""
        hint = self._floating_hint(ctx)
        if not self._typing:
            return hint
        return {
            FLOATING_HINT: TYPING_HINT,
            TRANSPARENT_HINT: TRANSPARENT_TYPING_HINT,
            TRANSPARENT_NO_INK_HINT: TRANSPARENT_NO_INK_TYPING_HINT,
        }.get(hint, hint)

    def _floating_hint(self, ctx: ToolContext) -> str:
        """`_hint` for placed text.

        Indexed reads the palette's per-index alpha, never `transparent_index`
        alone: a palette can hold a second alpha-0 entry that it misses.
        Styled text says only whether it is hollow, or that it places nothing
        when the letters knock out every pass: what it lands is the stack,
        never the primary alone.
        """
        if self._styled is not None:
            if not self._styled.passes:
                # Hollow, with every pass knocked out by the letters.
                return TRANSPARENT_NO_INK_HINT
            return HOLLOW_HINT if self._styled.hollow else FLOATING_HINT
        document = ctx.document
        if document.kind is PixelKind.INDEX8:
            alphas = document.palette.alphas
            index = ctx.palette_index
            if index < len(alphas) and alphas[index] == 0:
                return TRANSPARENT_HINT
            return FLOATING_HINT
        if ctx.primary_color[3] != 0:
            return FLOATING_HINT
        if effective_blend(self, document) is OVERWRITE:
            return TRANSPARENT_HINT
        return TRANSPARENT_NO_INK_HINT

    def _glyph(self, ctx: ToolContext, text: str) -> tuple[np.ndarray, Point, np.ndarray | None]:
        """`text` in the current options: its coverage, its top-left relative
        to the click (Align's shift included), and the ramp-position map a
        gradient fill reads, None for a solid fill. A gradient takes
        `text_render.layout`, whose block is the same pixels, for its per-line
        boxes; solid keeps `render`, which builds no per-line coverages.

        Cached on every input the render reads, one entry: a colour or style
        edit while text floats finds it and reruns only the passes.
        """
        gradient = self.option("fill") == text_style.FILL_VERTICAL
        key = (
            text,
            self.option("family"),
            self._style("bold"),
            self._style("italic"),
            int(self.option("size")),
            self.option("rendering"),
            int(self.option("line_spacing")),
            self.option("align"),
            int(self.option("letter_spacing")),
            bool(self.option("underline")),
            bool(self.option("strikethrough")),
            gradient,
        )
        if self._fill_cache is not None and self._fill_cache[0] == key:
            return self._fill_cache[1]
        face = text_render.face_for(key[1], bold=key[2], italic=key[3])
        options = dict(
            rendering=key[5],
            line_spacing=key[6],
            align=key[7],
            letter_spacing=key[8],
            underline=key[9],
            strikethrough=key[10],
        )
        if gradient:
            laid_out = text_render.layout(text, face, key[4], **options)
            ramp = text_style.ramp_positions(laid_out)
            coverage, offset = laid_out.coverage, laid_out.offset
        else:
            (coverage, offset), ramp = text_render.render(text, face, key[4], **options), None
        # The one place Align moves the block off the click: every placement reads this offset.
        shift = text_render.anchor_shift(
            text, face, key[4], align=key[7], letter_spacing=key[8]
        )
        glyph = (coverage, Point(offset.x - shift, offset.y), ramp)
        self._fill_cache = (key, glyph)
        return glyph

    def _preview(self, ctx: ToolContext) -> None:
        ctx.show_floating_preview(self._shown_block(ctx))

    def _origin(self, coverage=None, offset=None) -> Point | None:
        """Where a rendered coverage's top-left sits (the glyph's own by
        default), or None with nothing rendered to place."""
        if coverage is None:
            coverage, offset = self._coverage, self._offset
        if self._anchor is None or coverage is None or coverage.size == 0 or offset is None:
            return None
        return Point(self._anchor[0] + offset.x, self._anchor[1] + offset.y)

    def _block_rect(self) -> Rect | None:
        """The primary's floating block, unclipped: part of what a press or
        the cursor hit-tests, so a press on a copy is a press off it. Styled, the
        whole styled block, shadow included. A styled block with every pass
        knocked out (hollow text whose shadow sits under its letters) falls
        back to the glyph's own rect, so it can still be moved and edited."""
        if self._styled is not None and self._styled.passes:
            coverage, offset = self._styled.union, self._styled.offset
        else:
            coverage, offset = self._coverage, self._offset
        origin = self._origin(coverage, offset)
        if origin is None:
            return None
        height, width = coverage.shape
        return Rect(origin.x, origin.y, width, height)

    def _block(self, ctx: ToolContext) -> PixelBlock | None:
        """The primary's floating block itself, at `_block_rect`; one that
        lands nothing has an empty mask."""
        rect = self._block_rect()
        if rect is None:
            return None
        if self._styled is not None and self._styled.passes:
            return self._styled_block_over(
                ctx, self._styled, self._styled.arrays(), rect.top_left, None, landed=False
            )
        block = self._block_over(ctx, self._coverage, rect.top_left)
        if self._styled is not None:
            return replace(block, mask=np.zeros_like(block.mask))
        return block

    def _hits_block(self, ctx: ToolContext, x: int, y: int) -> bool:
        """Whether (x, y) is inside the floating block's rectangle, the half
        of `_inside` that can reach past the frame."""
        rect = self._block_rect()
        return rect is not None and rect.contains(Point(x, y))

    def _shown_block(self, ctx: ToolContext) -> PixelBlock | None:
        """What the preview shows: the typed wording (nothing before the
        first key); the primary alone with no symmetry on, else it and its
        copies over one window.

        Not routed through the copies with nothing on, because that clips to
        the document and `_block` deliberately does not: its origin may sit
        off the canvas, and the shown block keeps it there. On a large image
        the copies are `preview_symmetry`'s, as with tiling off, but the
        dither stays the one the commit stipples through.
        """
        coverage, offset = self._coverage, self._offset
        styled = self._styled
        if coverage is None:
            return None
        if styled is not None:
            return self._shown_styled(ctx, styled)
        origin = self._origin(coverage, offset)
        if origin is None:
            return None
        size = ctx.document.size
        height, width = coverage.shape
        rect = Rect(origin.x, origin.y, width, height)
        pattern = symmetry_pattern(size, ctx.symmetry)
        symmetry = preview_symmetry(rect, size, ctx.symmetry)
        if not symmetry.active:
            return self._block_over(ctx, coverage, origin, pattern, landed=True)
        copied = _copied_coverage((coverage,), rect, size, symmetry)
        if copied is None:
            return None
        window, (coverage,), copies = copied
        parts = tuple(copy.translated(-window.x, -window.y) for copy in copies)
        return self._block_over(ctx, coverage, window.top_left, pattern, parts, landed=True)

    def _shown_styled(self, ctx: ToolContext, styled: StyledText) -> PixelBlock | None:
        """`_shown_block` for a styled block: every pass through one set of
        copies, shown per part as the unstyled block is."""
        origin = self._origin(styled.union, styled.offset)
        if origin is None or not styled.passes:
            return None
        size = ctx.document.size
        height, width = styled.shape
        rect = Rect(origin.x, origin.y, width, height)
        pattern = symmetry_pattern(size, ctx.symmetry)
        symmetry = preview_symmetry(rect, size, ctx.symmetry)
        arrays = styled.arrays()
        if not symmetry.active:
            return self._styled_block_over(ctx, styled, arrays, origin, pattern)
        copied = _copied_coverage(arrays, rect, size, symmetry)
        if copied is None:
            return None
        window, arrays, copies = copied
        parts = tuple(copy.translated(-window.x, -window.y) for copy in copies)
        return self._styled_block_over(ctx, styled, arrays, window.top_left, pattern, parts)

    def _styled_block_over(
        self, ctx, styled: StyledText, arrays, origin: Point, pattern, parts=None, landed=True
    ) -> PixelBlock:
        """`_block_over` for a styled block's `arrays` (`StyledText.arrays`,
        copied or not) at `origin`.

        Indexed stipples each pass through `pattern` and writes its index, a
        later pass winning, as the commit does. Truecolour shows the stack's
        source (alpha `A`), and under a layer mode what it composites to
        (`landed`, the shown block only, as `_block_over` takes it). A
        gradient fill's paint is worked out per part from the ramp.
        """
        document = ctx.document
        arrays, ramp = styled.split(arrays)
        height, width = arrays[0].shape
        if parts is None:
            parts = (Rect(0, 0, width, height),)
        mask = np.zeros((height, width), dtype=bool)
        if document.kind is PixelKind.INDEX8:
            pixels = np.full((height, width), ctx.palette_index, dtype=np.uint8)
            for part in parts:
                local = part.slices()
                for layer_pass, coverage in zip(styled.passes, arrays):
                    hit = stipple_mask(
                        _fraction(coverage[local]),
                        origin.x + part.x,
                        origin.y + part.y,
                        pattern=pattern,
                    )
                    value = text_style.pass_paint(
                        layer_pass, None if ramp is None else ramp[local]
                    )
                    if isinstance(value, np.ndarray):
                        hit &= _opaque_indices(value, document.palette.alphas)
                        value = value[hit]
                    pixels[local][hit] = value
                    mask[local] |= hit
            return PixelBlock(
                pixels=pixels,
                kind=document.kind,
                origin=origin,
                palette=document.palette,
                mask=mask,
            )
        pixels = np.zeros((height, width, 4), dtype=np.uint8)
        for part in parts:
            local = part.slices()
            part_ramp = None if ramp is None else ramp[local]
            colours = [text_style.pass_paint(layer_pass, part_ramp) for layer_pass in styled.passes]
            stacked = text_style.stack([coverage[local] for coverage in arrays], colours)
            pixels[local] = stacked.source()
            mask[local] = stacked.union > 0
        target = self._landed_mode(ctx, styled=True) if landed else None
        if target is not None:
            layer_pixels, mode = target
            bounds = Rect.from_size(document.size)
            for part in parts:
                inside = part.translated(origin.x, origin.y).intersect(bounds)
                if inside.is_empty:
                    continue
                local = inside.translated(-origin.x, -origin.y).slices()
                inked = mask[local]
                if not inked.any():
                    continue
                before = layer_pixels[inside.slices()][inked]
                source = pixels[local][inked]
                pixels[local][inked] = composite_source(before[None], source[None], mode)[0]
        return PixelBlock(
            pixels=pixels,
            kind=document.kind,
            origin=origin,
            palette=None,
            mask=mask,
        )

    def _landed_mode(self, ctx, styled: bool = False) -> tuple[np.ndarray, BlendMode] | None:
        """`(layer pixels, mode)` when the shown block should be what lands:
        a layer mode other than Normal, a colour with alpha (unstyled only:
        styled text lands its stack), the layer still there."""
        document = ctx.document
        if document.kind is PixelKind.INDEX8 or (not styled and ctx.primary_color[3] == 0):
            return None
        index = document.layer_index_by_uid(self._layer_uid)
        if index is None:
            return None
        layer = document.layers[index]
        mode = blend_for_layer(self, layer)
        if mode is OVERWRITE or mode is BlendMode.NORMAL:
            return None
        return layer.pixels, mode

    def _block_over(
        self, ctx, coverage, origin: Point, pattern=None, parts=None, landed=False
    ) -> PixelBlock:
        """`coverage` at `origin` as a block in the current colour, stippled
        through `pattern` on an indexed document.

        `parts` are block-local rects holding every nonzero coverage value,
        the whole block when None. Only they are thresholded or scaled: copies
        at opposite corners make a window the size of the image, and doing
        that work across the empty gap between them cost about 50 ms per move
        at 5000x5000. Outside them the mask is False, as it would be anyway.

        `landed` (the shown block only, never the hit-tested one) makes a
        layer mode's inked pixels what the commit would composite there, per
        part and inside the document; off-canvas pixels keep the scaled colour.
        """
        document = ctx.document
        height, width = coverage.shape
        if parts is None:
            parts = (Rect(0, 0, width, height),)
        mask = np.zeros((height, width), dtype=bool)
        if document.kind is PixelKind.INDEX8:
            pixels = np.full((height, width), ctx.palette_index, dtype=np.uint8)
            for part in parts:
                mask[part.slices()] = stipple_mask(
                    coverage[part.slices()],
                    origin.x + part.x,
                    origin.y + part.y,
                    pattern=pattern,
                )
            return PixelBlock(
                pixels=pixels,
                kind=document.kind,
                origin=origin,
                palette=document.palette,
                mask=mask,
            )
        red, green, blue, alpha = ctx.primary_color
        pixels = np.empty((height, width, 4), dtype=np.uint8)
        # One packed word per pixel, alpha 0 until a part scales it.
        packed = np.asarray((red, green, blue, 0), dtype=np.uint8).view(np.uint32)[0]
        pixels.view(np.uint32)[..., 0] = packed
        for part in parts:
            local = coverage[part.slices()]
            pixels[part.slices()][..., 3] = np.round(alpha * local).astype(np.uint8)
            mask[part.slices()] = local > 0
        target = self._landed_mode(ctx) if landed else None
        if target is not None:
            layer_pixels, mode = target
            bounds = Rect.from_size(document.size)
            for part in parts:
                inside = part.translated(origin.x, origin.y).intersect(bounds)
                if inside.is_empty:
                    continue
                local = inside.translated(-origin.x, -origin.y).slices()
                inked = mask[local]
                if not inked.any():
                    continue
                before = layer_pixels[inside.slices()][inked]
                pixels[local][inked] = paint_composite(
                    before[None], ctx.primary_color, coverage[local][inked][None], mode
                )[0]
        return PixelBlock(
            pixels=pixels,
            kind=document.kind,
            origin=origin,
            palette=None,
            mask=mask,
        )

    # ------------------------------------------------------------------
    # Ending
    # ------------------------------------------------------------------

    def commit(self, ctx: ToolContext) -> None:
        """Land the floating text in hand, following the Shapes pattern: one
        mask, one `record_pixel_diff`. Safe with nothing outstanding, as
        every commit path needs; a placement with nothing visible typed ends
        here without a word, since there is nothing to land."""
        anchor = self._anchor
        offset, coverage = self._offset, self._coverage
        # Restyled from the current colours, as the unstyled path reads them; the glyph is cached.
        styled = self._styled_for(ctx, coverage, offset, self._ramp)
        layer_uid = self._layer_uid
        if not self.is_live:
            self._reset(ctx)
            return
        # After the nothing-outstanding test, so an empty placement on a
        # layer locked since its press never hears "Not applied".
        if not ctx.check_commit_to(layer_uid):
            # Locked or hidden since the press: nothing was written, so this is a cancel.
            self.on_cancel(ctx)
            return
        self._reset(ctx)

        document = ctx.document
        index = document.layer_index_by_uid(layer_uid)
        if index is None:
            # The layer this text started on is gone.
            return
        layer = document.layers[index]
        if styled is not None:
            self._commit_styled(ctx, layer, index, styled, anchor)
            return

        height, width = coverage.shape
        rect = Rect(anchor[0] + offset.x, anchor[1] + offset.y, width, height)
        size, symmetry = document.size, ctx.symmetry
        copied = _copied_coverage((coverage,), rect, size, symmetry)
        if copied is None:
            return
        window, (coverage,), copies = copied
        clipped = clip_coverage(coverage, document.selection, window)
        if clipped is None:
            return

        region = layer.pixels[window.slices()]
        if document.kind is PixelKind.INDEX8:
            value = ctx.palette_index
            mask = stipple_mask(
                clipped, window.x, window.y, pattern=symmetry_pattern(size, symmetry)
            )
            if not mask.any():
                return
            stored = region[mask].copy()
            if (stored == value).all():
                return
            region[mask] = value
        else:
            mode = blend_for_layer(self, layer)
            colour = ctx.primary_color
            if mode is not OVERWRITE and colour[3] == 0:
                # Lands nothing visible; the composite would still zero hidden RGB.
                return
            mask = clipped > 0
            if not mask.any():
                return
            # Only the masked pixels: a copied window can be the whole image.
            stored = region[mask].copy()
            new_values = paint_composite(stored[None], colour, clipped[mask][None], mode)[0]
            if np.array_equal(stored, new_values):
                return
            region[mask] = new_values

        layer.touch()
        # Each copy rather than the window, which spans the gap between them.
        for copy in copies:
            ctx.invalidate(copy, layer)
        packed = None if mask.all() else pack_mask(mask)
        commands.record_pixel_diff(
            document, window, packed, stored, index, description="Text"
        )

    def _commit_styled(self, ctx, layer, index: int, styled: StyledText, anchor) -> None:
        """`commit` for a styled block: every pass through one set of copies,
        one mask, one `record_pixel_diff`.

        Indexed clips each pass by the selection and stipples it through the
        one pattern, a later pass's pixels winning, since an index write does
        not blend. Truecolour stacks the passes with the selection's feather
        applied once, then lands the stack: `composite_source` under Normal
        and the layer modes, `blend_through` under Overwrite.
        """
        if not styled.passes:
            return
        document = ctx.document
        height, width = styled.shape
        rect = Rect(anchor[0] + styled.offset.x, anchor[1] + styled.offset.y, width, height)
        size, symmetry = document.size, ctx.symmetry
        copied = _copied_coverage(styled.arrays(), rect, size, symmetry)
        if copied is None:
            return
        window, arrays, copies = copied
        arrays, ramp = styled.split(arrays)
        selection = document.selection
        region = layer.pixels[window.slices()]
        if document.kind is PixelKind.INDEX8:
            pattern = symmetry_pattern(size, symmetry)
            written = region.copy()
            mask = np.zeros(region.shape, dtype=bool)
            for layer_pass, coverage in zip(styled.passes, arrays):
                clipped = clip_coverage(_fraction(coverage), selection, window)
                if clipped is None:
                    continue
                hit = stipple_mask(clipped, window.x, window.y, pattern=pattern)
                if layer_pass.end is not None and ramp is not None:
                    # Only the hit pixels: a copied window can be the whole image.
                    rows, cols = np.nonzero(hit)
                    values = text_style.pass_paint(layer_pass, ramp[rows, cols])
                    keep = _opaque_indices(values, document.palette.alphas)
                    hit[rows[~keep], cols[~keep]] = False
                    written[rows[keep], cols[keep]] = values[keep]
                else:
                    written[hit] = layer_pass.paint.value
                mask |= hit
            if not mask.any():
                return
            stored = region[mask].copy()
            new_values = written[mask]
        else:
            allowed = None if selection is None else selection.coverage_window(window)
            mask = np.zeros(region.shape[:2], dtype=bool)
            for coverage in arrays:
                mask |= coverage > 0
            if allowed is not None:
                mask &= allowed > 0
            if not mask.any():
                return
            # Only the inked pixels: a copied window can be the whole image.
            inked_ramp = None if ramp is None else ramp[mask]
            stacked = text_style.stack(
                [coverage[mask] for coverage in arrays],
                [text_style.pass_paint(layer_pass, inked_ramp) for layer_pass in styled.passes],
                None if allowed is None else allowed[mask],
            )
            stored = region[mask].copy()
            mode = blend_for_layer(self, layer)
            if mode is OVERWRITE:
                new_values = blend_through(
                    stored[None], stacked.colour()[None], stacked.coverage()[None]
                )[0]
            else:
                new_values = composite_source(stored[None], stacked.source()[None], mode)[0]
        if np.array_equal(stored, new_values):
            return
        region[mask] = new_values

        layer.touch()
        for copy in copies:
            ctx.invalidate(copy, layer)
        packed = None if mask.all() else pack_mask(mask)
        commands.record_pixel_diff(document, window, packed, stored, index, description="Text")

    def on_cancel(self, ctx: ToolContext) -> None:
        """Escape on placed or empty text, a tool switch, a document swap.
        Nothing was ever written to the document, so the preview, the caret
        and the frame with its handles are the only things to take down;
        with nothing typed there is not even a preview, but the anchor still
        has to go, or the next press would be read as a click inside a
        placement that is no longer there."""
        self._reset(ctx)

    def _reset(self, ctx: ToolContext) -> None:
        self._anchor = None
        self._buffer = None
        self._typing = False
        self._coverage = None
        self._offset = None
        self._ramp = None
        self._styled = None
        self._layer_uid = None
        self._drag_from = None
        self._drag_mode = None
        self._box = None
        self._box_drag = None
        self._stashed = None
        ctx.show_floating_preview(None)
        self._show_caret(ctx)
        ctx.show_hint("")

    # ------------------------------------------------------------------
    # Ctrl+Z while live
    # ------------------------------------------------------------------

    def undo_step(self, ctx: ToolContext) -> bool:
        """Put back one typing run (consecutive inserts, consecutive
        deletes, a paste, a cut), typing again if the text was placed.

        A step that would leave nothing visible is not taken as a step: the
        whole placement goes instead, with text through `discard_for_step_back`
        (declined here, so the canvas reaches it and a Redo brings the block
        back), and with nothing visible silently, taking the press, so a
        Ctrl+Z with a placement up never reaches the document's history.
        """
        if self._anchor is None or self._buffer is None:
            return False
        buffer = self._buffer
        if buffer.can_undo and buffer.undo_text.strip():
            buffer.undo()
            self._typing = True
            self._render(ctx)
            return True
        if self.is_live:
            return False
        self._reset(ctx)
        return True

    def can_undo_step(self, ctx: ToolContext) -> bool:
        # Any placement: `undo_step` steps it back or ends it.
        return self._anchor is not None

    def can_redo_step(self, ctx: ToolContext) -> bool:
        if self._anchor is not None and self._buffer is not None and self._buffer.can_redo:
            return True
        # Only with nothing up: a stash brought back over a placement replaces it.
        return self._anchor is None and self._stashed is not None

    def redo_step(self, ctx: ToolContext) -> bool:
        if self._anchor is not None and self._buffer is not None and self._buffer.can_redo:
            self._buffer.redo()
            self._typing = True
            self._render(ctx)
            return True
        stash = self._stashed
        if stash is None or self._anchor is not None:
            return False
        self._stashed = None
        if ctx.document.layer_index_by_uid(stash.layer_uid) is None:
            # The layer this text started on is gone: nothing to bring back.
            return False
        self._anchor = stash.anchor
        self._box = stash.box
        self._layer_uid = stash.layer_uid
        self._buffer = text_edit.TextBuffer(stash.text)
        self._buffer.set_caret(stash.caret)
        self._typing = stash.typing
        # Align may have changed while the block was away, with nothing up to re-align.
        self._align_to_box()
        self._render(ctx)
        return True

    def discard_for_step_back(self, ctx: ToolContext) -> None:
        """Drop the floating text as `on_cancel` does, recording what a Redo
        needs to bring it back exactly, the typing mode and caret included."""
        record = None
        if self.is_live:
            record = _DiscardedText(
                text=self._text,
                anchor=self._anchor,
                layer_uid=self._layer_uid,
                typing=self._typing,
                caret=self._buffer.caret,
                box=self._box,
            )
        self.on_cancel(ctx)
        self._stashed = record

    def forget_step_history(self) -> None:
        self._stashed = None


__all__ = ["ALIGN_CHOICES", "TextTool"]
