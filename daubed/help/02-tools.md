# Tools

Every tool below is listed with its default key. Every key is rebindable - see
[Keyboard and Preferences](04-keyboard-and-preferences.md) for where. Each
tool is described in full in its family's section, listed below the table.

| Tool | Key | What it does |
|---|---|---|
| Pencil | `P` | Single pixels and one-pixel lines. |
| Brush | `B` | Soft-edged freehand painting. |
| Eraser | `E` | Takes alpha out instead of painting colour in. |
| Spray | `A` | An airbrush that builds density while held still. |
| Smudge | `U` | Pulls the colours under the brush along the stroke. |
| Clone Stamp | `C` | Paints a copy of another part of the layer. |
| Effect Brush | `J` | Paints an adjustment or effect on with a brush. |
| Smart Fill Brush | `J` | Paint over a spot; on release it is filled from around it. |
| Liquify | `W` | Pushes, twirls, puckers and bloats the pixels under the brush. |
| Fill | `F` | Flood fill. |
| Recolour | `R` | Replaces one colour with the drawing colour, leaving the rest alone. |
| Gradient | `G` | A two-point gradient in one of five shapes. |
| Shapes | `D` | Rectangles, ellipses, polygons, stars, arrows, a heart and a cross. |
| Line/Curve | `L` | A line through any number of nodes, straight or curved, with optional end caps. |
| Text | `T` | Typed wording, rasterised when it lands. |
| Picker | `K` | Samples the drawing colour from the active layer. |
| Select, Ellipse, Lasso, Wand | `S` | Four ways to make a selection. |
| Move Selection | `M` | Moves the selected **pixels**. |
| Move Selection Bounds | `M` | Moves the selection **outline** only. |
| Pan | none | Drags the view. Optional, hidden until turned on. |
| Zoom | none | Zooms in, out or to a dragged box. Optional, hidden until turned on. |

## Painting tools

**Pencil** (`P`). Draw single pixels and one-pixel lines. Size is always 1 px;
use Brush for larger strokes. Spacing stays adjustable, and switching back to
another tool keeps that tool's settings. **Pixel-perfect** (off by default)
drops the corner pixel wherever a stroke turns in an L, so quick freehand lines
step diagonally instead of doubling their corners; it matters at Spacing 1, and
a stroke that ends on a turn keeps its last pixel. Tip is shown on the strip
like every sized tool's, but at the Pencil's fixed 1 px every tip paints the
same single pixel.

**Brush** (`B`). Soft-edged freehand painting. On a truecolour document the
edge blends; on an indexed one there is no colour to blend towards, so the
edge dithers between the drawn index and what was already there instead.

![The tool options strip showing the Brush's Size, Tip, Hardness, Anti-alias, Edge, Blend, Spacing and Smoothing](images/02-tools-options-brush.png)

*The Brush's options in the tool options strip, wrapped onto four rows by a
narrow window.*

Hardness sets how much of the dab is solid before the fade starts; Anti-alias
is a separate question, softening the rim by a fraction of a pixel whatever
the hardness, so a hard round dab can still have a smooth outline. It is off
by default, it does not change the brush's width (with Smoothing at 0 below
400% zoom a size-2 stroke comes out a little lighter instead), and above size
2 it smooths the Round tip only, so it has no effect on Full round and Square
there (at sizes 1 and 2 every tip is the same block, so every tip is smoothed;
size 1 draws a soft line a pixel wide). With Anti-alias on and the view zoomed
to 400% or more, or at any zoom with Smoothing above 0, dabs are placed
between pixels too, so diagonal and curved strokes stay smooth; Spacing then
measures straight-line distance.

Edge chooses how a partly covered pixel, at a soft or anti-aliased rim, is
painted on a truecolour image. Smooth, the default, paints it partly, so the
rim fades toward the colour; Stipple paints each such pixel fully or not at
all, in an ordered dither pattern fixed to the image, so the rim stays made
of whole pixels of the one colour. An indexed image always stipples, and
Edge is greyed there.

With Anti-alias on, Smoothing averages the stroke's path over a few screen
pixels so diagonals and curves drawn with a mouse come out smooth instead of
stepped, at any zoom; the stroke trails the pointer by that much while you
drag and catches up when you let go. Higher values smooth more and round off
sharp corners more. 0 turns it off.

Blend paints with any of the layer blend modes, Multiply to glaze a shadow or
Screen to lift a highlight; a stroke blends with the active layer's own pixels
(on a transparent part of the layer it paints as Normal), once, however often
it crosses itself, and the next stroke blends again. Overwrite replaces the
pixels instead, alpha included, so painting with a transparent colour erases;
a soft edge fades the old pixel toward the colour. Blend is greyed to
Overwrite on an indexed image.

Size 1 paints a single pixel, like the Pencil (a soft one with Anti-alias on),
but keeps Blend, and a semi-transparent colour still blends once per stroke.
At size 1 Hardness has no visible effect, but stays set for when the size goes
up. At size 2 Hardness works only with Anti-alias on.

**Eraser** (`E`). Takes alpha out instead of painting colour in. Hardness and
Edge work the same as the Brush's; Strength caps how much alpha one stroke can
take out, so a soft or partial erase leaves the colour underneath intact
rather than replacing it with nothing. Anti-alias also works as the Brush's
does, off by default: it softens the rim of the erase whatever the hardness,
on the Round tip above size 2 and on every tip at sizes 1 and 2, and zoomed to
400% or more its dabs sit between pixels. The Eraser has no Smoothing.

An indexed image writes its palette's transparent index instead of touching
alpha, so there a soft, partial or anti-aliased rim dithers to that index; the
Eraser is unavailable if the palette has no transparent index to write. Size 1
erases a single pixel (a soft one with Anti-alias on). At size 1 Hardness has
no visible effect, but stays set for when the size goes up. At size 2 Hardness
works only with Anti-alias on.

**Spray** (`A`). An airbrush that builds density while the button is held
**still**, not while it travels - dwell to darken, don't drag for it. By
default it scatters whole pixels on both kinds of image: on an indexed image
it writes the drawn index outright rather than inventing a blended colour,
and on a truecolour one it scatters through the same pattern, so the sprayed
look survives on both. Anti-alias fades each speck in on a truecolour image
while keeping the scatter, and gives a long dwell the Brush's soft rim on the
Round tip; on an indexed image it dithers that rim only. Scatter picks the dot
pattern: Random, or Bayer for an ordered dither. Flow sets how fast a dwell
builds density. Hardness (40 unless you change it) works as the Brush's: it
sets how much of the dab builds at full speed, so at a low Hardness the
middle fills in first and the rim thickens more slowly. Blend works as the Brush's
does, Overwrite included: once per stroke, and greyed to Overwrite on an
indexed image.

## Smudge, Clone Stamp, Effect Brush and Smart Fill Brush

**Smudge** (`U`). Drag to pull the colours under the brush along the stroke,
the way a finger smears wet paint. Strength sets how far the colour is
carried: at 0 nothing moves, and at 100 with Hardness 100 the patch you
pressed on is pushed along unchanged, which with a Square tip at a small size
nudges pixels. Unlike the Clone Stamp it reads the image as it paints, so the
direction you drag in matters.

Colour dragged over transparency lays down partly transparent colour, and
dragging transparency over colour thins it. On an indexed image nothing is
blended: the smear dithers between indices already in the image, the
transparent one included, so no new colour ever appears. The selection limits
where the smear lands, but colour from outside it is still picked up and
carried in. At sizes 1 and 2 Hardness has no visible effect, but stays set for
when the size goes up.

**Clone Stamp** (`C`). Hold `Ctrl` and click to set where to copy from, then
paint to copy the active layer from there. The first stroke fixes the distance
between the source and the brush, and every later stroke keeps it until you
`Ctrl`+click again. From then on the source marker follows the pointer at that
distance, so it always shows where the next stroke copies from. A stroke
copies the pixels as they were when it started, so painting over what it has
just copied does not smear it.

Hardness and Anti-alias work as the Brush's do: at Hardness 100 with
Anti-alias off, the defaults, the copy is hard-edged; below 100 its edge
blends the copy into what is already there, and on an indexed image dithers
between the copied index and the existing one instead. Anti-alias softens the
rim whatever the hardness, on the Round tip only, and with it on and the view
zoomed to 400% or more the dabs sit between pixels, though each copied pixel
still comes from the same distance away. A transparent part of the source
fades the destination toward transparent where the edge is soft, as it makes a
hole where the copy is solid.

![A Clone Stamp stroke copying part of an orb sprite into empty space, with the source marker on the original](images/02-tools-clone-stamp.png)

*Mid-copy: the small circle on the original is the source marker, and it
follows the brush outline at the distance the first stroke fixed.*

Match tone, off by default, is for copying across uneven lighting, where a
plain copy has the right detail and the wrong brightness. The drag paints the
plain copy, and when you release, the copy's colour and brightness shift to
meet what surrounds the stroke while its own detail stays. It matches tone,
not contrast: a copy taken from a dark area keeps its flatter detail on a
bright one. And where the stroke's edge crosses a line the source does not
have in the same place (a mortar joint, a board gap), a short streak bleeds in
from that point; lining the source up, as for any clone, avoids it. A copy
onto an empty area has nothing around it to match and stays plain, and so does
a very large stroke, which the status bar says. Truecolour only: on an indexed
image the box is greyed, since there are no in-between colours to shift a copy
through.

The selection limits where pixels land, not where they are copied from. Until
a source is set the pointer shows that there is nothing to copy. The source
belongs to the image it was set on: switching to or opening another image
drops it. With View > Tiling set to anything but None, `Ctrl`+click a tile
copy beside the image to copy from the image pixel it shows; the source marker
moves onto that pixel.

**Effect Brush** (`J`). Paints the result of an adjustment or effect instead
of a colour: pick one from Effect on the Options strip, then paint, and the
image under the stroke becomes what that menu item would have made of it.
The list holds most of the Adjustments and Effects items that can show a
preview, addon ones included. The brush uses the effect's current settings,
the ones its own menu item holds. To change them, press Settings... on the
Options strip: its window can stay open while you paint, each change applies
to the next stroke, and its preview goes when you paint. Revert puts back
the settings it opened with; another tool closes it. Running the menu item
at other settings moves them too, and undoing that run keeps the setting.
An effect with a random seed paints with the seed last stored; its menu item
draws a new one each time it opens. Settings is
greyed, and says why, for an effect with nothing to set (Invert Colours) or
one that cannot open on this image.

Dodge, Burn and Sponge head the list. Each is a fixed adjustment: Dodge
lightens by one stop of Exposure, Burn darkens by one, and Sponge takes the
colour out, leaving grey. They do not read or change what Exposure and
Vibrance are set to, and Settings is greyed for them. Strength is their
amount: lower it for a light touch, and go over a place again for more.

Hardness and Anti-alias shape the edge as the Brush's do, fading the effect
in towards the middle of the dab, and Edge, Spacing and Smoothing work as the
Brush's do. Strength caps how much of the effect one
stroke applies; a second stroke over the same place applies more. A stroke
reads the layer as it was when the stroke began, so crossing its own path
does not blur a blur. The selection limits where the effect lands. An effect
that cannot run on this image says why in the status bar and paints nothing,
and one whose current settings change nothing (Curves at a straight line)
paints nothing and adds no undo step. An effect is worked out a patch at a
time as the stroke reaches it, so a slow one (Blur at a large radius, some
addon effects) can hold the stroke for a moment each time it enters a new
part of the image.

On an indexed image an effect that works in palette indices (Median,
Pixelate, the distortions) paints what its menu item would. A colour
adjustment's menu item changes the palette there; the brush never does.
It moves each pixel under the stroke to the palette colour nearest the
adjusted one, keeping the pixel's transparency, so the result is only as
close as the palette allows, and a small adjustment that reaches no other
palette colour says so and paints nothing. Unlike the menu item, this works
inside a selection. The Settings window's preview there shows the menu
item's palette change over the whole image, not the nearest-colour result
the brush paints. An effect that changes transparency is refused, and a
soft edge dithers, as the Brush's does.

**Smart Fill Brush** (`J`, pressed again after the Effect Brush). Paint over
a spot, a seam or a stray label, and when you let go everything the stroke
touched is filled with patches copied from around it, as Effects > Texture >
Smart Fill... fills a selection. The stroke shows as a marching-ants outline
while you paint and changes nothing until you let go; Escape before then
drops it. Each stroke is one fill and one undo step.

Sample area, Sample from, Fill direction, Patch size, Variation and Seed mean
what they mean in Smart Fill's dialog, measured around the stroke rather than
around a selection. Sample area starts smaller here, 16 pixels, since a spot
needs only the image near it. The brush's edge is always hard, so the filled
area is exactly what the outline showed. A selection limits the stroke as it
limits any brush, and on a truecolour image a feathered selection fades the
fill out where the selection does. On an indexed image only palette colours already in the
layer are written, and the palette is not changed.

A fill that takes a moment shows a progress bar with Cancel, which leaves
the image as it was. A stroke with nothing around it to copy from, one
covering the whole layer, or one too wide for Sample from Whole layer to
reach across, says why in the status bar and changes nothing.

## Liquify

**Liquify** (`W`). A brush that moves the pixels already there instead of
painting new ones: enlarge a head, bend a horn, shift a feature of a texture.
Mode picks what a stroke does:

- **Push** drags the pixels under the brush along with it.
- **Twirl Right** and **Twirl Left** turn them clockwise or anticlockwise for
  as long as the button is held, whether the pointer moves or stays still.
- **Pucker** pulls them in toward the brush centre while the button is held,
  and **Bloat** pushes them out from it.
- **Restore** puts back the pixels from before the first stroke, wherever
  you paint it.

A held Twirl, Pucker, Bloat or Restore stops if the window loses focus, even
with the button still down: let go and press again to carry on.

Size is the brush's width, from 1 to 256 pixels: wider than the painting
tools go, since the brush has to span what it reshapes. The brush is always
round, so there is no Tip. Hardness sets how far out from the centre the full
effect reaches; the rest fades to nothing at the rim, at any Hardness.
Strength sets how far one pass moves the pixels.

Liquify stays live from its first stroke - see [A tool that stays
live](#a-tool-that-stays-live). Strokes build up one warp, and the image is
always redrawn from the pixels as they were before the first stroke, so
twenty small strokes soften it no more than one does. Enter, Finish or
picking another tool lands them all as one undo step; Escape throws them all
away; `Ctrl+Z` steps back one stroke. Locking or hiding the layer part-way
stops further strokes and steps back, and the strokes already made still
land.

A selection holds pixels in place: nothing outside it changes, and a
feathered selection fades the warp out where the selection does. Pixels
inside it can still show content pulled in from outside. Changing the
selection lands the strokes made so far, and the next stroke starts a new
warp, so Restore then reaches back only that far. Select All waits: the
strokes land when the next one begins, and Escape before then still throws
them away.

On a truecolour image, Sampling chooses how a moved pixel is read. Nearest
Neighbor, the default, copies whole pixels: edges stay hard and no new colour
appears. Bilinear blends each pixel from its neighbours: smoother, and
slightly soft. Supersampling averages four blended reads per pixel, smoothing
edges further. Changing Sampling lands the strokes made so far. On an indexed
image every pixel written is a copy of one already in the layer, so the
colours stay the image's own and the palette is not changed; expect to tidy
stray pixels afterwards, as after rotating pixel art.

Edge chooses what a stroke pulls in from past the layer's edge. Transparent,
the default, pulls in transparency, so pushing a sprite away from the edge
opens a clear gap there. Clamp repeats the nearest edge pixel instead, so a
figure cut off at the image's edge stays filled to it. On an indexed image
whose palette has no transparent entry, Edge is always Clamp. Changing Edge
lands the strokes made so far.

With a Mirror on, every stroke is repeated across the mirror line - see
[Mirror painting](#mirror-painting). Tiling does not reach Liquify: a stroke
does not wrap across a seam.

## Filling and recolouring

**Fill** (`F`). Flood fill. Match chooses the area, as on the Wand:
Contiguous, the default, fills the matching area connected to the pixel you
click; Global fills every matching pixel on the layer instead, even ones the
click's area does not touch, still only inside the selection. Hold the Shift
key as you click for Global on that click only, whatever Match says. Shift is
read when you click, so letting go of it afterwards keeps that fill global,
and pressing it after clicking does not make an ordinary fill global.
Fully-transparent pixels all match each other regardless of their colour
channels, so a sprite's empty surround fills in one click even where it holds
more than one transparent index.

Tolerance and the Per channel button beside it work as the Wand's do (see
[Selections and Moving](05-selections-and-moving.md)): at 0 % the fill takes
only the exact colour you click, above 0 % it compares colours, and either way
it paints the drawing colour, by Blend, over everything it matched. With Alpha
mode on Premultiplied, the default, an opaque colour never fills into fully
transparent pixels, even at 100 %. Blend chooses how the colour mixes with the
pixels it fills. Overwrite, the default, replaces them, alpha included, so a
transparent colour clears the area. Normal and the layer modes mix it in, so
Multiply tints a flat area. An indexed image always overwrites.

Change Match, Alpha mode, Per channel, whichever of Tolerance and the channel
limits is in use, Blend, or the drawing colour after a fill and it redraws in
place from the same click, undone in one step with the fill (two if a save
fell in between). That stops at the next click, Enter, or a switch to another tool or
image, so press Enter before picking the next fill's colour. A Shift-click
fill stays global through every such redraw.

**Recolour** (`R`). A dab that replaces one colour with the drawing colour and
leaves every other pixel alone, so you can paint straight across an outline
without touching it. The colour replaced is the one under your first click,
or, with Reference set to Secondary colour, whichever of the two colours you
are not painting with. Tolerance and the Per channel button beside it work as
the Wand's do (see [Selections and Moving](05-selections-and-moving.md)): at 0
%, the default, it replaces only that exact colour (on an indexed image, the
same palette index, so two entries that look identical are still two different
colours to it); above 0 % it compares colours, always measured from the colour
being replaced.

Shading decides what a matched pixel becomes: Flatten, the default, paints the
drawing colour over everything matched; Keep moves each matched pixel by the
difference between the colour being replaced and the drawing colour, so a
shaded area keeps its lighter and darker shades in the new colour, and each
pixel keeps its own transparency. On an indexed image Keep picks, for each
shifted colour, the nearest palette entry with the same transparency, so
(with Shift from on Reference) the colour you clicked becomes the drawing
colour only when the two are equally transparent. If either colour is fully transparent, Keep paints as Flatten,
since an invisible colour has no shading to keep.

Shift from decides what Keep measures that difference from. Reference, the
default, moves the colour being replaced onto the drawing colour. Matched
average moves the average of every pixel the stroke can recolour instead
(every match under Global, the touched patch under Contiguous), so it does not
matter which shade of a band you start on. With an exact match (Tolerance 0)
the two are the same. Each stroke measures its own average, so a band
recoloured over several strokes can shift by a slightly different amount in
each.

With Alpha mode on Premultiplied, the default, an opaque colour never matches
fully transparent pixels, even at 100 %.

Flood chooses Global, which recolours every matching pixel the stroke passes
over, or Contiguous, which recolours only the matching patch you first clicked
in; with Reference set to Secondary colour there is no clicked pixel to start
from, so it works as Global whatever Flood says. Holding the Shift key as you
start a stroke makes that one stroke Global whatever Flood says, and letting
go of Shift partway through does not change it back; Flood itself keeps its
setting.

Hardness softens the dab's edge the way the Brush's does, on a truecolour
image only: an indexed one would have to dither the edge, so there every swap
is clean. At size 1 Hardness has no visible effect, but stays set for when the
size goes up. At size 2 Hardness works only with Anti-alias on. Anti-alias,
off by default, softens the rim of the dab on a truecolour image as the
Brush's does (on the Round tip above size 2 and on every tip at sizes 1 and
2), and zoomed to 400% or more its dabs sit between pixels; it never softens
the edge between pixels that match and pixels that don't, which stays as sharp
as the match. On an indexed image Anti-alias is greyed, since there every swap
is clean. With Shading on Flatten, a semi-transparent drawing colour blends
over the pixels it recolours even at 100, as it does with the Brush, except in
a stroke started at size 1, where it replaces them unless Anti-alias is on; on
Keep the drawing colour's transparency is not used.

**Gradient** (`G`). Drag a two-point gradient across five shapes: Linear,
Linear Reflected, Radial, Diamond and Conical. Shape picks the field, Repeat
chooses how it continues past the two endpoints (None, Wrapped or Reflected),
and Mode chooses whether it interpolates the two drawing colours or dissolves
each pixel's own existing opacity to nothing. Blend chooses how Colour mode's
ramp meets the layer: Overwrite, the default, replaces it, alpha included;
Normal and the layer modes paint it over, so a clear endpoint fades out. An
indexed image always overwrites. Stays live the same way Line/Curve and Text
do - see [A tool that stays live](#a-tool-that-stays-live) - so drag either
endpoint or the line itself, then press Enter, click Finish, or press Escape
to cancel. On an indexed image, Colour mode stipples between the two endpoint
palette indices instead of blending, and Alpha mode stipples between a pixel's
own index and the palette's transparent index, unavailable if the palette has
none. Hold the Constrain key (Shift by default) while dragging, the first
drag or an endpoint, to snap the line to 45-degree steps; it can be pressed
or let go partway through.

![A live black-to-white Linear gradient with its two endpoint handles joined by a line](images/02-tools-gradient.png)

*A live gradient: drag either square handle or the line, then press Enter
to keep it.*

## Shapes, lines and text

**Shapes** (`D`). Choose a figure in the Shape picker, then drag out its box.
The picker has icons and hover tips for rectangles (plain or rounded), an
ellipse, triangles, a diamond, a pentagon, a hexagon, an octagon, stars,
directional arrows, a heart and a cross. The shape stays on screen, not yet
drawn, when you let go, the same way Line/Curve does - see [A tool that
stays live](#a-tool-that-stays-live) - so you can still change its options
before pressing Enter or clicking Finish to land it; pressing to start
another shape lands the pending one first. Style chooses an outline,
a solid fill, or both at once; with both, the outline takes the drawing colour
and the fill the other one, and a right-drag swaps the pair. Width is the
outline thickness, measured inward from the shape's own edge, so a thicker
outline eats into the interior rather than growing the shape. Hold the
Constrain key (Shift by default) to make the box square; the figure stretches
to fit it. For example, the ellipse becomes a circle, but the hexagon is
taller than a regular hexagon. You can press or let go of the key partway
through a drag, and the shape follows at once; Constrain can be rebound under
Edit > Preferences > Keybinds, Drawing modifiers.

Anti-alias, off by default, smooths every shape's curves and diagonal edges;
horizontal and vertical sides stay crisp, so a rectangle draws the same either way, and an
indexed image stipples the soft edge instead. Blend chooses
how the shape mixes with the layer:
Normal, the default, lays a semi-transparent colour over the image and a fully
transparent one draws nothing; Overwrite writes the colours as they are, alpha
included, so a transparent one cuts a hole; the layer modes blend it in. An
indexed image always overwrites.

**Line/Curve** (`L`). Drag a straight line, then bend it into a curve before
landing it - see [A tool that stays live](#a-tool-that-stays-live) for how.
Width is the line thickness, odd or even, up to 65; Style chooses solid,
dashed or dotted. Tip, Hardness, Anti-alias, Edge and Blend work as the
Brush's do, and with Anti-alias on the line's edge is smooth at every zoom,
since the line knows its exact shape. Blend's default is Normal, so a
semi-transparent colour lays over the image and a fully transparent one draws
nothing unless Blend is Overwrite, which cuts a hole with it. Nodes picks the
type each new node gets. Start cap, and End cap under the button beside it,
finish either end plainly, round, with a dot, or with an arrowhead pointing
out of the line; Cap size, under the same button, makes a dot or arrowhead
that many widths plus two pixels across, at most 260 pixels.

**Text** (`T`). Click and type: a caret appears at the click and the text
draws on the canvas as you type it. Ctrl+Return places it. Font, Bold,
Italic, Size, Rendering, Blend, Line spacing and
Align all re-render it live as you change them (Bold and Italic have no effect
on a family with no bold or italic file). Rendering is Hard by default, solid
pixels with no partial edge, or Smooth, anti-aliased edges, or Sharp,
anti-aliased with narrower edges: each letter starts on a whole pixel and
its edge is steeper, so stems read crisper. Sharp draws one letter at a time,
so a font's ligatures are dropped, and below 12 px it draws as Smooth, since
the steeper edge would thin small letters. Align says which
part of the text sits at the click: its left edge, its centre or its right
edge (the widest line's, for several lines), so centred or right-aligned text
grows the right way and changing Align reflows it around the same point. Line
spacing can go down to -16 to pull the lines of a loosely spaced font
together. While it floats the text sits in a frame with a square at each
corner. Drag a corner sideways to set the frame's width: the words wrap
inside it at the same font size, breaking at spaces, and the frame's height
follows the lines. A word wider than the frame runs past its edge rather than
being split. The other side of the frame stays put, and Home and End go to
the ends of a wrapped line as it shows. Double-click a corner to give the text
its own width back. With a width set, Align lines the text up inside the
frame, and changing Align keeps the frame where it is. Escape stops typing
and keeps the text; then drag or arrow-key it into place, or double-click it
to type again. Stays live the same way
Line/Curve does - see [A tool that stays live](#a-tool-that-stays-live) - so
click away from it, press Enter, or click Finish to land it and start a new
one there. Rasterised once, at commit: it is pixels from then on, not editable
text.

![The word Hello drawn on the canvas by the Text tool while it is still being typed, framed with a square at each corner and the move square above](images/02-tools-text.png)

*Text while typing: it draws as you type, and stays editable until it is
placed. Drag a corner of its frame to wrap it to a width.*

Text can be styled while it floats, and every style re-renders it live like
the options above. Each style is a checkbox (or, for Fill, a list) in the
options strip, with its settings behind the "…" button beside it.

- Fill: Solid, the default, paints the letters in the primary colour.
  Vertical gradient runs each line from the primary colour at its top to End
  colour at its bottom, so every line of a block starts afresh rather than
  the block sharing one ramp. On an indexed image the gradient uses End index
  instead, and each row takes a palette index between the primary index and
  End index, so a run of neighbouring palette entries gives clean bands and
  no colour is invented. Rows that fall on a fully transparent entry are
  left unpainted.
- Outline rings the letters in the **secondary** colour, while the letters
  take the primary. That is the reverse of Shapes, where the outline takes
  the drawing colour and the fill the other one. Width is the
  ring's thickness. Position chooses Outside (around the letters, the
  default), Inside (eating into them) or Centre (straddling their edge).
  Corners chooses Round, which follows the letter shapes (a 1 px outline
  skips the diagonal neighbours), or Square, which keeps sharp corners.
- Shadow casts a copy of the letters, and of their outline, behind them.
  X and Y move it right and down (negative values go left and up), Blur
  softens it, Opacity sets how strongly it shows, and it has its own colour
  (truecolour) or palette index (indexed).
- Glow draws a soft halo around the letters and their outline. Spread
  grows its solid core first, Radius sets how far it fades out, and it has its
  own Opacity and colour or index, as the shadow does.
- Underline, and behind its button Letter spacing and Strikethrough.
  Underline and Strikethrough draw a line under or through each line of text
  in the letters' own colour, so an outline rings them too. Letter spacing
  adds pixels between letters (negative pulls them together); spaced letters
  lose the font's own pair kerning, so a letter can shift by a pixel.

With Outline, Shadow or Glow on and a fully transparent fill (both ends
transparent, for a gradient), the text draws hollow: the outline, shadow and glow land around
letters that keep the layer's own pixels, rather than cutting holes as plain
transparent text does. On an indexed image every style writes exact palette
indices: a hard outline or unblurred shadow writes its index outright, and a
blurred shadow or a glow stipples through the same ordered pattern the Brush
uses rather than inventing a blended colour.

## The Picker

**Picker** (`K`). Samples the active layer (not the flattened image) and sets
the drawing colour or palette selection to whatever is under the cursor. A
right-button pick sets the secondary colour (or secondary palette entry)
instead, the one right-button painting uses. Records no history: picking changes nothing in the document. Zoomed in far
enough, an outline marks the one pixel it will sample, as it does a one-pixel
Pencil, with no Mirror or Tile copies.

After picking chooses what happens when you let go of the button: Do not
switch, the default, stays on the Picker; Switch to previous tool goes back to
the tool you were using before you chose the Picker. A drag keeps picking
until you let go, and a click outside the image, off the tile copies, picks
nothing and switches nowhere; with View > Tiling set to anything but None, a
click on a copy picks the image pixel that copy shows.

## Selecting and moving

**Select, Ellipse, Lasso, Wand** (`S`). Four ways to make a selection, sharing
one key - press it again to cycle to the next. Hold `Ctrl` while dragging to
add to the current selection, `Alt` to subtract from it, or `Ctrl+Alt` to
intersect with it; the Options strip names the combine mode in use. The
Constrain key (Shift by default, pressed at any point in the drag) makes a
Select or Ellipse drag a square or circle, and Shift makes a Wand click select
every match in the layer. A click without dragging clears the selection in the
first three tools, but only when replacing it: with `Ctrl`, `Alt` or
`Ctrl+Alt` held the click changes nothing. To select a single pixel, zoom in and drag a little inside
it. [Selections and Moving](05-selections-and-moving.md) has the rest.

**Move Selection** (`M`). Drags, resizes and rotates the **pixels** under the
selection.

**Move Selection Bounds** (`M`). Drags the selection **outline**, leaving the
pixels exactly where they are. It can also resize and rotate the outline,
with the same handle frame Move Selection uses. Shares its key with Move Selection - two
answers to "move what is selected", one for the content and one for the frame.

## Pan and Zoom

Two optional tools, hidden until you tick **Show Pan and Zoom in the Tools
panel** on the Tools tab in Preferences. Middle-drag pans and `Ctrl`+wheel
zooms from any tool whether they are shown or not, which is usually quicker:
picking Pan or Zoom is an ordinary tool switch, so a floating moved piece or
a live shape lands as it would on picking any other tool.

Neither has a default key; bind either in **Preferences > Keybinds**.

**Pan**. Drag with the left button to move the view.

**Zoom**. Click to zoom in one step at the pointer, right-click to zoom
out one step, or drag a box to zoom to the largest step at which the box
fits, centred on it. `Escape` mid-drag drops the box and leaves the zoom
alone.

While they are hidden their keys do nothing, though they stay listed and
rebindable on the Keybinds tab.

## Size and tip

The Brush, Eraser, Recolour, Spray, Clone Stamp, Smudge, Effect Brush and
Smart Fill Brush take an adjustable Size, the dab's width in pixels, odd or even (the Spray and Clone Stamp start
at size 3). Pencil's Size stays disabled at 1 px. Every tool with a Size has a
Tip: Round, Full round (a fuller circle, so size 5 is a 5x5 circle) or Square
(the whole box, so size 3 is a 3x3 block). An even size centres on the
top-left corner of the pixel under the pointer, which the outline shows. At
sizes 1 and 2 every tip is the same block, so Tip makes no difference there.

Liquify has a Size as well, up to 256 pixels and with no Tip: its brush is
always round.

`]` and `[` make the active tool's size one larger or one smaller, without
taking the pointer off the canvas: the Size of those adjustable tools and of
Liquify, the Width of Shapes and Line/Curve, and the Text tool's font Size. Each press is
one step, odd and even sizes alike, and stops at the tool's own smallest and
largest value. A pending shape, line or text re-renders at the new size and
stays pending. Shapes' Width has no effect with the Filled style, though the
keys still change it. Pencil's size keys grey because its Size is fixed. Every
other tool has no size for these keys to change. `Ctrl+]` and `Ctrl+[`
change it by a larger step, and `Alt`+wheel over the canvas by one per
notch. See [Keyboard and Preferences](04-keyboard-and-preferences.md) for
the step's size and for rebinding them.

## Mirror painting

With **View > Mirror > Mirror Horizontally** or **View > Mirror > Mirror
Vertically** on, what you paint is repeated across a mirror line, and with both on into all four
corners. The Pencil, Brush, Eraser, Recolour, Spray, Clone Stamp, Smudge,
Effect Brush, Smart Fill Brush and Liquify repeat every dab; Shapes, Line/Curve, Text, Fill and Gradient land their
mirror image along with what you draw. The whole mirrored stroke, shape or
fill is still one undo step, and Escape takes back a stroke in progress or a
shape not yet landed, copies and all. A soft edge on an indexed image
dithers as the exact mirror of its twin, so a symmetric sprite stays
symmetric pixel for pixel. The brush outline shows at every mirrored
position too. Move Selection, Move Selection Bounds, the selection tools,
the Picker and Offsets lay down no new paint, and ignore the toggles.

Each line starts on the image's centre. To move one, drag the small triangle
at either end of it, just outside the image; the status bar says where the
line now sits. A line runs along a pixel edge or through the middle of a
pixel, so zoom to 2x or more to choose between the two.
**View > Mirror > Centre Mirror Lines** puts both back. Each open image keeps its own
lines until it is closed, and they are not saved with it. Anything that
changes the image's size (a crop, a resize, Canvas Size) shows the lines
centred again, and undoing it brings a moved line back. A tool's own handle
out past the edge, such as a Gradient endpoint, takes a press before the
triangle does.

![One brush stroke repeated into all four corners across the two mirror lines](images/02-tools-mirror.png)

*Both mirror lines on: one stroke in the top left lands in all four corners.*

- The selection is not mirrored: a copy that lands outside it paints
  nothing.
- With a moved line a copy can land partly or wholly off the image: only the
  part on it paints, and a Fill or Recolour seed off the image floods
  nothing.
- A shape, line or text drawn across the mirror line overlaps its own twin,
  and the two merge into one symmetric shape. A shape's outline stays on top
  of its fill there, as it does within one shape.
- Text lands its exact mirror image, letters reversed at the mirrored place.
  A press on the copy lands the text and starts a new placement there,
  rather than dragging the copy.
- A Gradient covers its whole region, so it is folded rather than repeated:
  the half holding the start point shows the gradient you drew, and the
  other half its mirror. Drag the start across the line and the fold follows
  it.
- The Clone Stamp gives the mirrored side the mirror image of what it copies
  on yours. Where a stroke crosses the mirror line, the copy and its twin
  overlap: a hard-edged copy shows the one painted later, and a soft one
  blends both, the twin over your side's copy, as a hard-edged one does too
  with Match tone on. So keep a mirrored clone stroke to one side of the
  line.
- The Spray's twins add their density together where they overlap near the
  mirror line, so it builds faster there.
- Each Smudge twin smears its own side, carrying its own colours in the
  mirrored direction, so a symmetric image stays symmetric. Near the mirror
  line the two overlap and each picks up what the other has just laid down,
  so keep a mirrored smudge stroke more than a brush width from the line if
  it has to stay exact.
- An Effect Brush twin reveals the effect at its own position: the blur of
  what is under the twin, not a mirror image of the blur under the pointer.
- Each Liquify twin warps as the mirror image of your stroke: a Push moves
  the opposite way across the line, and a Twirl turns the opposite way. A
  symmetric image of up to about four million pixels (2048 x 2048, say)
  stays symmetric, pixel for pixel at Nearest Neighbor. A larger one is
  warped on a coarser grid, and the two sides can then differ by stray
  pixels along a stroke.
  Where the twins overlap near the mirror line their pulls add up: Pucker,
  Bloat and a Push along the line work twice as fast there, and a Push
  straight across the line cancels out on it.
- An even size has no middle pixel, so with a mirror line through the
  middle of a pixel, a dab painted with the pointer on that pixel and its
  twin sit one pixel apart, and together paint one pixel wider than the dab.
- Fill with Match on Contiguous, and Recolour with Flood set to Contiguous,
  flood each twin from the mirror of your click (Recolour's first click).
  The colour matched is still the one you clicked, or one within Tolerance
  of it, so a twin starting on any other colour changes nothing. A global
  Fill (Match on Global, or a Shift-click), or a Recolour stroke started
  with Shift, has no twins to flood from: it already takes every
  matching pixel, so a mirror changes nothing about which ones match. The
  Recolour stroke's dabs are still mirrored as usual.
- Toggling either one mid-stroke changes the next stroke, not the one in
  progress. A pending shape, a live curve or gradient and floating text
  follow the toggle at once, since none of them has landed yet.

## Tile painting

**View > Tiling** picks one of four modes: **None** (the default every time
daubED opens), **Horizontal**, **Vertical** or **Both**. Set to anything but
None, every painting tool (the Pencil, Brush, Eraser, Recolour, Spray, Clone Stamp,
Smudge, Effect Brush, Smart Fill Brush, Shapes, Line/Curve, Text, Fill and Gradient) treats the image as a repeating
tile: with Horizontal a dab that runs off the right edge continues at the
left, with Vertical one off the bottom continues at the top, and with Both a
dab in a corner reaches all four. This is how a wall texture or a flat is painted seamless. The brush
outline shows the wrapped part as well, as soon as it crosses an edge. The
whole stroke is still one undo step, and Escape takes all of it back.
Shapes, lines and text wrap and repeat the same way a dab does, with no
copy limit to refuse them, and land every copy as one undo step.

A pending shape, a live curve or gradient and floating text follow a change
of mode or of Tiling Settings at once. A pending shape, line or text
shows its copies on the image, not on the tile copies beside it, until it
lands. On a large image, a pending shape, line or text shows only its mirror
copies while you drag, as with tiling off; every copy lands when it does.

The canvas shows copies of the image along the tiled edges: left and right
for Horizontal, above and below for Vertical, all the way round for Both.
A dab on a copy lands on the real image at the same place, so you can paint
across a seam while looking at it. That holds while the repeat interval
(below) divides the image's width and height evenly; at any other interval
the copies still show the image, but a dab there lands on the interval's own
copies.

**Show Tile Copies** (on by default) hides the copies when you want the room
on screen. Painting still wraps with them hidden: a press in the margin
around the image paints where it wraps to, and the outline shows where
before you press. **No Overpainting** makes the copies for viewing only:
painting stays on the image and nothing wraps: a stroke that runs off an
edge stops there, a press on a copy acts as a press beside the image with
Tiling at None (only the part of a dab or shape that reaches the image
paints), and a smaller interval in Tiling Settings repeats nothing either. The Picker and the Clone Stamp's `Ctrl`+click still
read the pixel a copy shows. Both choices are remembered between sessions.

![A brick texture surrounded by its tile copies, with a stroke crossing the right-hand seam](images/02-tools-tile-preview.png)

*Tiling set to Both: the image in the middle, its copies around it, and a
stroke that runs off the right edge carrying on at the left.*

Tile and Mirror combine. With a Mirror toggle on too, every mirrored dab
wraps as well, which paints a symmetric seamless tile.

**View > Tiling > Tiling Settings...** sets how far apart the copies repeat. By
default the interval is the image's own width and height, which is the
wrap above. A smaller **Interval across** or **Interval down** repeats every
dab several times over the image itself: at 16 on a 64-pixel-wide image,
one dab paints four. **Shift** slides each row of copies right of the one
above, for brickwork, and needs Tiling set to Both. While an interval is
smaller than the image, the canvas draws a line at each place the pattern
repeats, stepped by the shift. The lines hide once zooming out puts them
closer together than 8 screen pixels, and while No Overpainting is ticked,
since painting then repeats nothing. The dialog says how many copies the
tool you have would make, and against which limit (or that it has none);
with No Overpainting ticked it says painting makes no copies instead.
When an interval doesn't divide the image (or, with Tiling set to Both, the
shift doesn't line the rows up), that pair of edges stops wrapping, and the
status bar and the dialog say so.
daubED remembers the intervals, shift and copy counts between sessions, but
Tiling still starts at None every time it opens.
**Anchor x** and **Anchor y** move where the pattern's repeat starts, so a
brick pattern can line up with art already in the image: read a brick's
corner off the status bar and type it in. The anchor moves the lines, the
dither and spray pattern inside each repeat, and where a gradient's ramp
wraps, but not where copies land. On a mirrored axis with no Shift the
gradient stays between the mirror lines, so there the anchor moves only the
lines and the dither. Each image keeps its own anchor until it is closed.
It belongs to the image's size: a crop, resize, canvas size change or
rotation that changes the size puts the repeat back at the corner, and
undoing it brings the anchor back. A flip leaves the numbers as they are.
**Copies across** and **Copies down** limit the repeat to a short run
instead of the whole image: at 3 across, a dab paints itself and the next
two copies to its right, wherever the stroke is, and a shape, line or text
lands three times in a row. Each counts the dab itself, so 1 turns that
axis's tiling off, and Unlimited (the default) is the repeat across the
whole image described above. With Mirror on too, the mirrored copy's run
goes the other way, to the left (or up), and with a Shift its rows lean the
other way too, so the picture stays symmetric. A limited axis never wraps:
a run that leaves the image does not come back at the other edge, and a
press off the image paints only what its own run reaches. The canvas draws
no repeat lines on a limited axis. Shift applies only when both axes are
limited or neither is; with just one limited it is ignored, since each
row's run would slide further along and make a diagonal. As without a
limit, a Shift as large as the interval across slides each row a whole copy
along, so the rows stand straight. A Gradient ignores the counts, other
than 1, and still repeats over its whole region. For a fixed block of
bricks that starts at a cell corner rather than at the stroke, select that
block first instead: copies outside the selection paint nothing.

## How each tool tiles

With Tiling on, each tool meets the seam in its own way.

- The selection is not repeated: a wrapped copy that lands outside it paints
  nothing.
- The Clone Stamp reads across the seam as well as painting across it, so a
  source that runs off one edge copies from the other.
- The Smudge paints across the seam, and each copy smears its own
  neighbourhood, but a smear does not carry across a seam: where the brush
  comes back in at the other edge it starts a new smear, picking up what is
  there rather than what it was carrying.
- The Effect Brush paints across the seam, but the effect is worked out as
  its menu item works it out, so a blur at one edge does not read from the
  other.
- The Smart Fill Brush's stroke wraps across the seam, but the fill copies
  patches only from inside the image, never across an edge, so a spot on the
  seam is filled from one side of it.
- Liquify does not cross a seam: with Tiling on it warps under the pointer
  only, and at its mirror images with a Mirror on. Its outline shows no tile
  copies.
- Fill with Match on Contiguous, and Recolour with Flood set to Contiguous,
  flood across the seam: a region that leaves one edge and comes back in at
  the other is one region. A Fill floods from every copy of your click, matching the colour you
  clicked, so at a small interval one click fills every brick. A press on
  the ring or in the margin takes its reference colour from the image pixel
  it wraps to. A Fill with Match on Global, or clicked while holding the
  Shift key (the keyboard key, not the Tiling Settings field of the same
  name), fills every matching pixel once, with no copies.
- The Clone Stamp, Recolour and Fill cross an edge only when the edges meet:
  when the interval divides the image's width (or height) evenly, and with a
  shift, when the rows line up again at the bottom edge. Otherwise each
  copy that runs off the image copies nothing there, and Recolour or Fill
  pressed off the image paints nothing, even where the outline shows copies
  on it.
- A Gradient covers its whole region, so it repeats rather than running on:
  each brick between the interval lines gets the same ramp, laid as you
  drew it in the brick holding the start point, so the ramp jumps at the
  lines between bricks. At the image's own size it is unchanged, and a start
  on a tile copy there draws as if started where it wraps to.
  With a Mirror on too, the ramp folds back instead of jumping, at the mirror
  line and at each of its copies half an interval apart, as it does at the
  centre with no tiling. With a Shift and a Mirror together, the
  copies repeat across more often than the bricks do, at the largest step
  that divides both the interval across and twice the shift (every 8 pixels
  at interval 16 and shift 4), so the gradient repeats at that step too and
  the stretch it runs through unbroken is not one brick.
- The soft-edge dither on an indexed image repeats every 8 pixels, and
  every copy dithers exactly as the dab, shape, text or gradient it repeats.
  Where an interval, or the image's width or height, is not a multiple of 8,
  the pattern starts over at each line where the copies meet, which only a
  soft edge running across that line shows.
- A very small image or interval with a large brush would need hundreds of
  copies of every dab. Past 256 a stroke's press does nothing and the status
  bar says so; a smaller brush, a wider interval, fewer Mirror toggles or
  one Tiling axis instead of Both brings it under. A Fill has a limit of its own: past 3000 copies
  of the click it fills nothing and says so, and a wider interval or fewer
  axes brings it under. A global Fill makes no copies, so this limit
  does not apply to it; switching Match back to Contiguous after one past
  the limit says so and leaves the fill as it was. Shapes, lines, text and gradients have no limit.
- Toggling either one mid-stroke changes the next stroke, not the one in
  progress. Both start off every time daubED opens.

## A tool that stays live

Line/Curve does not land on release the way a stroke does. Drag
out the straight line first (hold the Constrain key, Shift by default, to snap
its angle to 15-degree steps); on release, with Nodes on Bezier (the default),
it grows two handles, one and two thirds of the way along, so the curve
starts out exactly that straight line.
From there, shape it as many times as you like until you are done:

| Press on | Plain | With Ctrl |
|---|---|---|
| A node | Drag it (Constrain: 15-degree steps) | Delete it, down to two nodes |
| A round handle | Drag it (Alt: that handle alone, for a sharp turn) | The same |
| The line | Add a node there and drag it | Add a node past the nearer end |
| Anywhere else | Land the line and start a new one | Add a node past the nearer end |

**Double-click a node** to change its type, in turn: Straight (a diamond, a
sharp corner), Bezier (a square with round handles to drag) or Spline (a
square with no handles, the line bending smoothly through it). Nodes in the
options strip is the type new nodes get, and changing it while a line is live
changes every node. The right button only drags nodes and handles, and
otherwise starts a line in the secondary colour. Nothing is written to the
image until you are done: `Ctrl+Z` on a live curve steps back through your
edits one at a time (a drag, an added or deleted node, a change of type)
rather than touching the document, since nothing has landed there yet.

![A live curve with its two end points and two interior handles on leashes](images/02-tools-line-live.png)

*A live Line/Curve after its first interior handle was dragged up: still
four points to drag, and nothing written yet.*

Press **Enter**, click the **Finish** button in the options strip, or click
anywhere on the canvas away from the line and its handles to land the curve
and start a new one. **Escape** throws the curve away instead. Move Selection and Move
Selection Bounds ([Selections and Moving](05-selections-and-moving.md)) stay
live the same way while something is lifted; the Finish button reaches
whichever tool is currently holding something, not Line/Curve alone.
Escape works the same while the keyboard is in the options strip or a
docked panel, unless an open list or menu takes it first, in which case
that Escape just closes it. A floating panel or strip keeps its Escape.

Text stays live the same way, floating rather than landed, from your first
keystroke until it is committed: change any of its options and it re-renders
in place rather than needing to be retyped. It has two states while it
floats:

- **Typing**, from the click that starts it. Keys go into the text, letters
  included, so a tool's key types its letter instead of switching tools.
  Return starts a new line; the arrows, Home and End, Backspace and Delete,
  and Ctrl with them, move and edit as in any text field; Shift extends a
  selection; Ctrl+A, Ctrl+C, Ctrl+X and Ctrl+V select, copy, cut and paste
  text. Click inside the text to put the caret there, drag to select,
  double-click to select a word. To move the text while typing, drag the
  square on a short stalk above the middle of its frame. **Ctrl+Return**, or
  Ctrl+Enter on the keypad (Edit > Place Text), places it and leaves any
  selection as it was. Ctrl+Z undoes your typing a run at a time, then
  throws the text away (Redo brings it
  back). Changing an option in the options strip hands the keyboard back
  to the text, so you can tick Bold and keep typing.
- **Placed**, after one Escape: the caret and the move square go, the text
  and its frame stay. Drag it from anywhere in the frame, or arrow-key it,
  into place; double-click it to type again. A second Escape throws it
  away. A placement with nothing typed yet ends at the first Escape.

Anywhere inside the text's frame counts as on it, gaps between letters
included. A click outside that frame, Enter (once placed), or Finish lands it
and starts a new placement from that click. A new placement starts empty. The
status bar says how to land or discard it for as long as it floats. If the paint colour is fully transparent (a palette
entry with no opacity, or a primary colour at alpha 0) the text shows
nothing on the canvas, and the status bar says what placing it would do. On
an indexed image, or with Blend set to Overwrite, it cuts holes: it writes
that transparent value, as the Pencil would. With any other Blend, anti-aliased
or not, it places nothing at all.

On a truecolour image Blend chooses how the text mixes with the layer, as the
Brush's does. Normal, the default, lays a semi-transparent colour over the
image; Overwrite replaces the pixels under the letters with the colour as-is,
alpha included (an anti-aliased rim fades the old pixel toward the colour);
Multiply and the other layer modes blend it in, and the
floating text previews that blend. A feathered selection softens the edge of
the text it cuts, hard-edged text included. Blend is greyed to Overwrite on an
indexed image.

Gradient draws itself while you make the first drag, and stays live the same
way once you release it: both endpoints grow handles you can drag to reshape
it, and pressing anywhere off both handles, on the line or not, drags both
endpoints together rather than landing it and starting a new one.
Changing Shape, Repeat, Mode or Blend in the options strip re-renders it in place
too, the same as Text's options do. Enter, Finish, or picking another tool
lands it as one undo step; Escape throws it away and leaves the image exactly
as it was before you started.

Shapes stays live the same way from the moment you let go of the drag: the
shape stays on screen but is not yet part of the image. Changing Shape, Style
or Width, or either drawing colour, redraws it in place. Enter, Finish, or
picking another tool lands it as one undo step and leaves any selection in
place, and pressing on the canvas again lands it and starts the next shape
there. Escape throws it away, and `Ctrl+Z` on a pending shape removes it in
one press, with `Ctrl+Shift+Z` bringing it back.

Liquify stays live the same way from its first stroke: each stroke after it
adds to one warp, shown as you make it. Enter, Finish, or picking another
tool lands the lot as one undo step; Escape throws every stroke away and
leaves the image as it was before the first. `Ctrl+Z` steps back one stroke
at a time and `Ctrl+Shift+Z` forward again. After a very long session the
earliest strokes can no longer be stepped back, and the status bar says so:
paint Restore over them instead. Clicking a row in the History panel throws
the whole session away, as Escape does. Pressing on another layer, changing
the selection or changing Sampling or Edge lands the strokes made so far
first.
Saving while it is live writes the image as it looks, and the strokes stay
live.

## Why some tools share a key

Pressing a shared key again walks to the next tool in its group rather than
doing nothing: `S` cycles Select → Ellipse → Lasso → Wand → back to Select,
`M` cycles Move Selection → Move Selection Bounds, and `J` cycles Effect
Brush → Smart Fill Brush. This groups tools that answer the same underlying
question - "how do I select a region?", "move what?", "brush on an
effect" - under one key instead of four or two separate ones to
remember. A tool's panel button shows which key it is on and, if it shares
one, who else is in the group; Help > Keyboard Shortcuts shows the same
for every command in the program.

## Sprite-work defaults, not options

On an indexed document, painting is always overwrite (never blended), and a
selection always clips to whole pixels. Those are not settings to find and
turn on: they are the only meaningful behaviour once a document's colours are
indices rather than continuous values, so there is nothing to configure.

On a truecolour document overwriting is a choice instead. The Brush, the
Spray, Line/Curve, Text, the Gradient and the Fill offer it as **Overwrite** in
their Blend list, which is why that list shows Overwrite, greyed, on an indexed
image; it is the Gradient's and the Fill's default. Shapes offers it too, with
Normal the default. The Pencil always writes the colour as-is, alpha included,
so painting with a transparent colour cuts a hole with it.

**The Anti-alias options are the exception**, on the Brush, the Eraser,
the Spray, Shapes, Line/Curve, the Clone Stamp and the Effect Brush, and Text's
Smooth rendering with them, and none is a contradiction: turning one on
does not blend a colour into an index the way a truecolour document's
anti-aliasing would, since there is still no such blend to make. Each
stipples its edge through the same ordered dither the Brush already uses on an
indexed image (the Eraser's with the transparent index, the Spray's through
its own Scatter pattern, the Clone Stamp's with the copied indices), trading a
hard edge for a softer-looking one built entirely out of the palette's own
indices. Each stays available on an indexed document for that reason, rather
than being greyed out the way the Brush's Edge is. Recolour's Anti-alias
greys there instead, since a recolour on an indexed image is always a clean
swap.

**Anti-alias** in the Effects menu is a different thing that happens to
share the name. The tool options above soften ink as it
is laid down; the effect smooths stair-stepped edges that are already in the
image, after the fact. On a truecolour image it lays down in-between colours.
On an indexed image it still never invents one, which keeps it within this
page's rule: where a smoothed pixel would sit nearer another existing palette
shade than its own, it takes that shade's index, the way a pixel artist
anti-aliases by hand. It only ever picks an entry with the pixel's own
transparency, so it never opens a hole or makes a pixel see-through, and a
pixel whose own colour is already the nearest keeps its index.

The effect's options: **Method** chooses between Stair-steps, which softens
the corners of short steps (1:1 and 2:1 diagonals), and Along edges, which
averages along each edge and so also smooths the long shallow steps of a 4:1
or 6:1 diagonal; **Strength** is how far toward the smoothed result to go,
from 0 (no change) to 100 (the default); **Reach** is how far along an edge
Along edges averages.
**Tolerance** lets nearly equal colours count as the same, for art that is
almost flat, such as a JPEG import. **Edges** smooths all edges, only the
outline against transparency, or only the edges inside the shape with the
outline kept crisp (Outline only is greyed on an indexed image, where the
outline's transparency never changes). **Wrap around edges** treats the image
as tiling, for textures and flats. Flat areas, isolated pixels and
horizontal or vertical single-pixel lines are left exactly as they are, and
under Along edges so are 45-degree ones that end inside the image (one that
runs off the edge of the image is softened beside it).
