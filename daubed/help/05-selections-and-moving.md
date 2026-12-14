# Selections and Moving

## Making a selection

Four tools share one key (`S`, see [Tools](02-tools.md#why-some-tools-share-a-key)): Select (rectangle),
Ellipse, Lasso and Wand. Every drag combines with whatever is already
selected according to a combine mode shown in the Options strip - Replace by
default, with a modifier held while dragging to combine another way instead:
`Ctrl` to add, `Alt` to subtract, `Ctrl+Alt` to intersect. A plain click
without dragging deselects, but only in Replace mode; under Add, Subtract or
Intersect it leaves the selection alone.

The Wand picks its region from the pixel you press on, shows it while the
button is down, and records it when you let go, like the end of a drag.
Moving before you let go does not change what it picked. Press `Escape`
before letting go to cancel it; once recorded, Undo is the way back.

![A Wand click on the clear ground around a sprite, the selection outline tracing the sprite's edge](images/05-selections-wand.png)

*One Wand click on the clear ground: the selection runs around the sprite's
outline, ready for Invert Selection to take the sprite instead.*

The Wand's **Match** chooses Contiguous, the matching area touching the pixel
you click, or Global, every matching pixel in the layer. Hold the Shift key as
you click for Global on that one click, while Match keeps reading what you
set. Shift only ever widens a click: with Match on Global it changes nothing.
It is read when you press, so letting go of it before releasing the button,
or before a redraw (below), keeps the click Global. Shift combines with the
other modifiers: `Ctrl+Shift` adds every match to the selection,
`Alt+Shift` subtracts them and `Ctrl+Alt+Shift` intersects with them, and
Shift alone combines the way the Mode control says. The match always comes
from the whole layer, not only from inside the current selection. On Select
and Ellipse, the Constrain key (Shift by default) makes a square or a circle,
whether held from the start or pressed partway through the drag, and the
Lasso ignores it.

The Wand's **Tolerance** widens what counts as a match. At 0 % it takes only
the exact colour you click (on an indexed image, the same palette index).
Above 0 % it compares colours: a pixel joins when none of red, green, blue or
alpha is further from the clicked pixel than the tolerance allows. Alpha takes
part, so a soft edge stays apart from the solid body it fringes. Two palette
entries with the same colour join at 1 %. Distance is always measured from the
pixel you clicked, never from neighbour to neighbour, so a smooth gradient
does not carry the selection across the whole image.

The **Per channel** button beside Tolerance opens separate limits for Hue,
Saturation, Value and Alpha. Turn on its checkbox and every pixel has to be
within all four limits, and Tolerance is ignored until you turn it off again. The starting limits select by
hue, with alpha matched exactly: every shade of the clicked colour, whatever its brightness. Hue
wraps round the colour wheel, so a red at 350 degrees and one at 10 are 20
degrees apart, and 100 % ignores hue. A grey has no hue, so greys match only
other greys unless Hue is at 100 %.

Change Match, Alpha mode, Per channel, or whichever of Tolerance and the
channel limits is in use, in the Options strip after a Wand click and the selection redraws in place from that same
click, combined the way the click was. Undo still takes the click and every
redraw back in one step (two if you saved in between). The redraw stops at
your next click, Enter (Commit and Deselect), a switch to another tool or
image, a new default set in Settings, or anything else that changes the
image or its selection. When a
redraw would be slow it waits until the slider stops moving. The Mode control is left out on
purpose: it is what you change to set up the next click. A Shift click stays
Global through every redraw, so changing Match after it redraws nothing.

## Selecting by colour, by index, or the rest

Three Edit menu commands select without a click on the image:

- **Select by Colour...** selects every pixel of the active layer near a
  colour you pick, with the Wand's Tolerance, Per channel limits and Alpha
  mode. It opens on the primary colour and the Wand's current settings, and
  outlines the region on the canvas as you change them. On an indexed image
  every palette entry holding the colour is selected, duplicates included.
- **Select Palette Range...** (indexed images) selects every pixel whose
  palette index lies between two numbers, inclusive.
- **Invert Selection** (`Ctrl+I`) selects everything the selection leaves
  out; with nothing selected it selects everything.

Both dialogs have a Mode, combining with the current selection as a
selection tool's drag does. One that would leave nothing selected greys its
OK. Each dialog's **?** button explains its options, and **Restore Defaults**
puts back the values it opens with when nothing has been used yet this
session (for Select by Colour, the primary colour and the Wand's settings).
All three can be recorded into a macro, which is how a macro works on
one region of each image ([Macros](08-macros.md#selecting-a-region)).

## Erasing a selection

`Delete` (Edit > Erase Selection) erases everything selected on the active
layer, the same way the Eraser does: truecolour pixels go fully transparent,
indexed ones become the palette's transparent index. The selection stays, so
you can fill or paint into it next. A floating piece lands first, so Delete
while moving erases the moved pixels where they now sit. A paste made with
nothing selected has no selection to erase, so Delete drops it, as `Escape`
does.

## Moving: two tools, two different things

Once something is selected, `M` reaches two tools that share a key for the
same reason `S`'s four do: they are two answers to one question, "move what
is selected".

- **Move Selection** picks up the *pixels* under the selection. Dragging,
  resizing or rotating it resamples them, and the hole left behind is
  transparent: the palette's transparent index on an indexed image, so a
  palette with no transparent entry refuses to lift at all. With nothing
  selected it lifts the whole image.
- **Move Selection Bounds** drags the *outline* only. The pixels underneath
  stay exactly where they are; only what is selected changes.

![A lifted piece inside its handle frame, with the round rotation grip above it](images/05-selections-move.png)

*Move Selection after a short drag: the lifted orb sits in its handle frame,
corner and edge handles to resize it, the round grip above to turn it.*

Both use the same handle frame once something is lifted or a bounds move
has started:

- Drag a corner or edge to resize.
- Drag the round grip above the frame to rotate, or right-drag anywhere on
  the frame - whichever is easier to reach.
- Hold the **Constrain key** (Shift by default, rebindable under Keybinds)
  while rotating to snap to 15-degree steps, or while dragging a corner to
  keep the original aspect ratio; it takes effect the moment you press or
  let go of it, even with the pointer still. On an edge it keeps the
  original aspect ratio too, resizing the frame the other way about its
  middle. To keep the shape earlier drags in the same edit stretched it to
  instead, set **Constrain key on a resize handle keeps** to
  Current proportions on the Tools tab in Preferences; it applies to
  corners and edges alike. Where the frame cannot sit exactly centred on whole
  pixels, it settles toward the bottom or the right as it grows, and toward
  the top or the left as it shrinks, so a shrink stays inside where it was.
- The **Sampling** option on the toolbar chooses how a resized or rotated
  piece is resampled, from the same six modes as Resize Image (see
  [Changing the Whole Image](09-changing-the-whole-image.md)). The piece's
  edge stays hard whichever you pick, and nothing from outside a lasso
  bleeds in. While you drag a handle the piece previews as Nearest
  Neighbor, so the drag keeps up; the chosen mode appears when you let go,
  and it is what lands. A large piece can take a moment in Bilinear,
  Bicubic, Lanczos or Supersampling, and shows a progress bar while it
  does. The bar has no Cancel: the piece always ends in the mode you chose.
- **RotSprite** is made for pixel art: it smooths stair-steps and keeps
  1-pixel lines joined, using only colours already in the piece. It also
  reshapes the piece's outline slightly, so the outline (and the selection
  around it) changes when you let go: a rotated rectangle loses a pixel or
  so at its corners. A turn of exactly 90, 180 or 270 degrees lands as
  Nearest Neighbor, which is already exact there. Pieces larger than about
  935x935 pixels are resampled Nearest Neighbor instead, and the status bar
  says so.
- On an indexed image Sampling offers Nearest Neighbor and RotSprite, the
  two modes that only ever copy a pixel that is already there. The other
  four are greyed, with the reason on hover: blending palette indices would
  invent colours the palette does not have. See
  [Indexed Images and Palettes](03-indexed-images-and-palettes.md) for why
  that rule exists.

`Ctrl+D` or Enter lands whatever a Move tool is holding and then deselects,
two undoable steps; switching tools only lands it. Escape cancels it instead, discarding what it
was holding.

With Move Selection, the arrow keys nudge the piece by one image pixel
whatever the zoom, and `Ctrl` with an arrow by ten. An arrow over a
selection that is not lifted yet lifts it first, as a press would.

Undo while a piece is still floating works in two presses: the first
`Ctrl+Z` puts back every drag, resize and rotation at once, leaving the
piece lifted where it started, and the second drops the lift (or the paste)
altogether.

## Cut, copy and paste

**Copy** (`Ctrl+C`) holds the selected pixels in the document's own kind:
from an indexed image it keeps the indices and the palette they belong to,
so copying and pasting inside one image is exact, with no colour matching
anywhere. A truecolour copy of the same pixels also goes on the system
clipboard, so other programs can paste it.

**Cut** (`Ctrl+X`) copies, then empties the area the same way Erase
Selection does. On an indexed image whose palette has no transparent entry
it refuses, since nothing there means "empty".

**Paste** (`Ctrl+V`) arrives as a floating piece that Move Selection is
already holding. A piece cut or copied in daubED keeps its source position
as long as any part overlaps the destination image, even if part lies
outside it. Otherwise it starts at the destination selection's top-left
corner, or the image's if nothing is selected. A copy from another program
has no source coordinates and uses that fallback too. Drag, resize or rotate
the piece like any lifted piece, then land it.

If you copied something in another program since, that is what Paste takes.
Pasting colours an indexed image's palette does not have
exactly offers to convert the image to truecolour instead of picking the
nearest entries; say no and nothing is pasted. Fully transparent pixels are
the exception: one whose leftover colour the palette lacks lands on the
palette's transparent entry instead, if it has one.

**Paste from History** (`Ctrl+Shift+V`, or Edit > Paste from History...)
offers the last 10 things you cut or copied in daubED, newest first, each
with a small picture, its size, whether it is indexed and which image it came
from. The key opens the list at the pointer when it is over the canvas, or in
the middle of the canvas otherwise, and the number keys pick a row. Choosing
an entry pastes it the same way Paste does, still exact for indexed pixels,
and makes it the current copy: it moves to the top, goes back on the system
clipboard, and a plain Paste after it pastes it again. Undo takes the paste
back but leaves the list in its new order. The tick on the top row means
plain Paste will read it; with no tick, something copied in another program
since is what Paste takes. Copying the same pixels again moves that entry to
the top rather than listing it twice. Very large copies push the oldest
entries out early, but the newest one is always kept.

The history holds only what you cut or copied in daubED, never what other
programs copy, and it lasts until you quit: closing an image keeps it, and
nothing is saved to disk. **Clear Clipboard History**, at the bottom of the
same menu, forgets every entry. If daubED's copy is still on the system
clipboard it is cleared from there too, so a later Paste cannot bring it
back; anything another program put there is left alone.

**Copy Selection** and **Paste Selection** carry the selection's *shape*,
not its pixels, as text on the clipboard, so the same outline can be
reused on another image. Paste Selection combines with what is already
selected the way a selection tool's drag does: hold `Ctrl` to add, `Alt` to
subtract, or both to intersect.

## Feathering a selection

**Edit > Feather Selection...** softens the selection's edge so it fades out
over a radius (1 to 50 px, 4 by default; the value you last used is offered
again until you quit) instead of stopping hard. It changes no pixels by
itself. The dialog outlines the feathered selection on the canvas as you move
the radius, and says when the result would have no edge to soften or no
pixel left more than half selected. Pixels near the edge are then
only partly selected, and everything that changes pixels through the
selection changes them only partly there: painting, fills, gradients,
effects, adjustments, Delete, cut and paste all fade out across the soft
edge, and Move Selection, flips, rotations and resizes carry the feather
along with the selection. Feathering an already feathered selection softens
it again. This is a different command from Effects > Feather Alpha, which
changes pixels: it fades the edge of the opaque part of the image (see
[Changing the Whole Image](09-changing-the-whole-image.md)).

What to expect:

- The marching ants trace where the selection is half selected, so after a
  feather its corners round off, while straight edges stay where they were. The
  tint beyond them fades out with the feather: that faint band is still
  partly selected, and Crop to Selection keeps it.
- A side of the selection that lies on the edge of the image stays solid,
  so feathering Select All does nothing, and says so.
- A large radius on a small selection can leave nothing half selected. The
  selection is kept, faintly, but has no ants, and the status bar warns you.
  A radius that would leave nothing selected at all is refused.
- A large radius on a big selection takes a few seconds, and shows its
  progress with a Cancel button. Cancel leaves the selection as it was, with
  no undo step.
- Truecolour images only. On an indexed image the command is greyed, since an
  indexed pixel cannot be changed by a fraction.
- The Spray tool scatters fewer dots near the soft edge rather than fainter
  ones, so the sprayed look survives. With its Anti-alias on, a long dwell
  there settles at the edge's own strength instead.
- Lifting a feathered piece with Move Selection and landing it where it was
  does not quite put the image back: a soft ghost of the edge is left
  behind. Undo is the way back.
- Smart Fill stays available under a feather whose soft edge reaches all four
  edges of the image, but then does nothing: it copies only from pixels
  wholly outside the selection, and too few are left.

Some things keep only the half-selected shape, the one the ants trace:

- **Copy Selection**, because the shape it puts on the clipboard cannot
  carry a feather.
- **Convert to Indexed**, because an indexed image cannot hold a
  feathered selection. A feather with nothing half selected is deselected.
- Pasting a feathered copy into an indexed image.

A `.daub` file keeps the feather. An older version of daubED opening that
file keeps only the half-selected shape.
