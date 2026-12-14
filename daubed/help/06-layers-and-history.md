# Layers and History

## The layer stack

The Layers panel lists every layer, bottom of the stack at the bottom of
the list, so what you see on screen top-to-bottom matches the panel
top-to-bottom. (A saved file stores its layers the other way round, bottom
first; the panel reverses that for display.) Each layer has its
own visibility toggle, opacity and blend mode (truecolour documents only -
see [Blend modes](#blend-modes)), and can be renamed, reordered, added, duplicated or deleted.
Double-click a row to rename it. **Add Layer** is `Ctrl+Shift+N` and
**Duplicate Layer** `Ctrl+Shift+D`; **Merge Layer Down** is `Ctrl+M`, or
`Cmd+E` on macOS, where `Cmd+M` minimises the window.

A layer can also be locked, with **Layers > Toggle Layer Lock** or the
padlock at the right of its row: a closed padlock is locked, a faint open
one is not. Clicking a row's padlock locks that layer without selecting
it. The tools, Cut, Erase Selection, Adjustments, Effects and the Layers
menu's Flip Layer, Rotate Layer and Offset Layer commands refuse to change
the pixels of a locked layer, or of a hidden one; the greyed menu item says
which layer is in the way. Locking guards the pixels only: a
locked layer can still be renamed, moved or deleted. Choose the command or
click the padlock again to unlock it.

![The Layers panel with three layers, Sun selected above Hills and a locked Sky](images/06-layers-dock.png)

*Three layers, top of the stack first: Sun is selected and shows its own
opacity and Screen blend below the list, and Sky is locked.*

An adjustment that changes the shared palette rather than any layer's
pixels still runs, since it changes every layer alike, locked and hidden
ones included. On an indexed image that is every colour and alpha
Adjustment except Colour to Transparency on a palette that already has a
transparent entry, which rewrites the active layer's pixels to that entry
instead, and Remove Background, whose Erase background writes the active
layer's pixels and whose Select outputs write nothing. The frame Effects (Gradient Map per Frame, Hue Shift per Frame,
Frame Jitter) refuse if any frame they would change is locked; a hidden layer
is not a frame, so it does not stop them. Frame Jitter stays in the menu,
since its Every setting decides which frames move: it names the locked frame
in the status bar after you press OK.

Each row shows a thumbnail of that layer's own content, even when the layer
is hidden, so you can tell layers apart without toggling them. Thumbnails
update when a stroke is finished rather than while you draw. Preferences >
Appearance sets their size, or turns them Off.

The Layers menu's **Raise Layer** (`Ctrl+PgUp`) and **Lower Layer**
(`Ctrl+PgDown`) move the selected layer one place up or down the stack.
**Move Layer to Top** (`Ctrl+Shift+PgUp`) and **Move Layer to Bottom**
(`Ctrl+Shift+PgDown`) take it straight to that end, as one undo step. Each
is greyed when the layer is already at the end it moves towards, or, with
several layers selected, when none of them can move that way.

The Layers menu's **Select Layer Above** (`Alt+]`) and **Select Layer
Below** (`Alt+[`) move the active row without wrapping. **Select Top Layer**
(`Alt+Home`) and **Select Bottom Layer** (`Alt+End`) go straight to an end.
They select, not reorder, and add no undo entry. Use these commands while
recording a macro to keep the layer move; ordinary row clicks are not recorded.

**Selecting several layers.** Ctrl+click a row in the Layers panel to add
it to the selection or take it out again; the active layer stays where it
was. Shift+click selects every row from the active one to the clicked one,
and Ctrl+Shift+click adds that range to the rows already selected. A plain
click on any row selects that row alone. The active layer is always part of
the selection, and while several are selected its row has a frame inside
the highlight. Toggle Layer Visibility, Toggle Layer Lock, Raise Layer,
Lower Layer, Move Layer to Top, Move Layer to Bottom, Duplicate Layer,
Delete Layer and the six flip, rotate and offset commands then act on every
selected layer as one undo step, as do the panel's buttons for the same
commands, its opacity and blend mode, and a click on a selected row's
checkbox or padlock. The two toggles give every selected layer the opposite
of the active layer's state, so a mixed selection ends up all shown or all
hidden. A flip, rotate or offset refuses if any selected layer is locked or
hidden, naming the topmost such layer, and moves none of them. Duplicating
leaves the copies selected; Delete needs at least one layer left out of the
selection. An item from the Adjustments or Effects menu runs on every
selected layer too: its dialog title says how many, the preview shows on
all of them, and the run is one undo step. A palette adjustment on an
indexed image and the per-frame Effects still run once, since what they
change is not one layer. A locked or hidden selected layer refuses the run,
naming that layer, and changes none of them. A dialog's
histograms and Pick Colour read the active layer; the values you choose
apply to every selected layer. Rename Layer, the tools and the Recolour
Wizard work on the active layer alone. The Layers menu's Merge Layer Down is
greyed while several are selected, and the panel's Merge button merges the
selection instead (below). The selection is not saved with the image, and
switching to another image clears it.

## Layer groups

Select the rows to collect, then choose **Layers > Group Layers** or click
**Group** in the Layers panel. Grouping adjacent siblings keeps the picture
unchanged. A scattered selection is gathered at the topmost selected row
first, which can change the picture. Groups can contain other groups, up to
eight levels deep. Click the triangle to collapse or expand a group without
selecting it. Collapse changes only the panel, not the image.

Select a group row to rename it or change its visibility, lock, opacity or
blend. Hiding or locking the group also hides or locks its members. To paint
or run a layer adjustment, select a layer rather than the group. Adding a
layer with a group selected puts it at the top inside that group.

In a truecolour image, **Pass Through** blends the members directly with
the layers below. Lowering the group opacity fades between that result and
the backdrop without the group. Choosing a blend mode, including **Normal**,
composites the members in isolation and then blends that result as one layer.
In an indexed image, groups organise layers but cannot change how they blend.

**Raise Layer** moves the top member out above its group; from directly below
an expanded group it moves a layer inside at the bottom. **Lower Layer** does
the reverse. Both skip over collapsed groups. Moving to the top or bottom
stays inside the current parent. Duplicate copies a group and all its members;
Delete removes them. **Layers > Ungroup Layers** removes just the group, keeping
its members but dropping its visibility, lock, opacity and blend settings.

## Merging and transforming layers

**Merge Down** combines a layer with the one beneath it into a single
layer, using its current opacity and blend mode, and is undoable like any
other edit. It is **Layers > Merge Layer Down** in the menu and the Merge
Down button in the Layers panel. A shape, gradient or other edit still in
progress is finished first, as its own undo step.

Merge Down refuses, in a "Cannot merge down" box saying why, on the bottom
layer, when the layer beneath is in a different layer group, and when
either layer of the pair uses a blend mode other than Normal while other
layers sit beneath the pair in its stack or group. Blend modes do not
combine in any order, so that merge would not match the screen: merge from
the bottom upwards, or set both layers to Normal first.

**Merge Selected Layers** (in the Layers menu, and the panel's Merge button
while several layers are selected) merges every selected layer into one, as
one undo step. The merged layer goes where the top selected one was, so
layers that sat between the selected ones end up beneath it, and it takes
the bottom selected one's name. Hidden selected layers, and in truecolour
those at 0% opacity, are dropped, so at least one has to show. It refuses,
naming the layer to change, when a layer between the selected ones overlaps
a selected layer beneath it, or when a selected layer uses a blend mode other
than Normal and the selection is not a block starting at the bottom of the
stack.

Both merge commands round combined truecolour pixels to 8-bit colour and
alpha. Even Normal blends can shift slightly. Where a Color Dodge, Color
Burn, Overlay, Soft Light or Hard Light layer or group above the merged
layers, or a group containing them, would magnify the shift into a visible
change, both commands refuse and name that layer or group. Both commands
refuse to merge
across a layer-group boundary; they merge layers, not group rows.

**Image > Flatten Image** (`Ctrl+Shift+F`) merges every layer into one,
exactly as the image looks on screen. Hidden layers are dropped, and in an
animation every frame is merged into one still picture; undo brings all of
it back.

**Flipping, turning and offsetting one layer.** **Layers > Flip Layer
Horizontal** and **Flip Layer Vertical** mirror the selected layer,
**Rotate Layer 180** turns it upside down, **Rotate Layer 90 Clockwise**
and **Rotate Layer 90 Anticlockwise** give it a quarter turn, and **Offset
Layer...** slides it, wrapping what falls off one edge round to the
opposite one, with the same dialog as the Image menu's Offset. Each works on
the whole layer, whatever is selected on the canvas, and on that layer
alone, or on every layer selected in the Layers panel: the other
layers, the selection and the sprite offset stay where they are, so one
frame of an animation can be mirrored without touching the rest. The
quarter turns are only offered on a square image, since a turned layer
would not fit any other canvas. A locked or hidden layer refuses all six.
Each is one undo step. The Image menu's own Flip, Rotate and Offset
commands change every layer at once (see
[Changing the Whole Image](09-changing-the-whole-image.md)).

## Alpha from Layer

**Layers > Alpha from Layer** replaces alpha on the active layer of a
truecolour image. Pick another layer from the same image, even a hidden or
locked layer or another frame. **Alpha** uses its stored alpha bytes; **Luma**
multiplies those bytes by the source's brightness. Both read the source at
matching canvas coordinates and ignore its opacity slider, blend mode and
the composite image. The source is not edited. The dialog reopens on the
mode and source last applied, even after an undo, while that layer still
exists; **Restore Defaults** clears both.

A selection limits the change on the target. Feathered selections blend the
new and old alpha; RGB never changes, so raising alpha can reveal previously
hidden colours. The command changes only the active image and layer and is
unavailable on indexed images or while recording a macro. To use the target's
own brightness or make alpha visible as grey, use [Luma / Alpha](09-changing-the-whole-image.md#alpha).
To move or mix RGB channels instead, use [Channel Mixer](09-changing-the-whole-image.md#colour).

## Importing layers from another file

**Layers > Import from File...** brings another image's layers into the
open document, each landing as a new layer. A `.daub` or `.ora` keeps its
own layer names; a layer from any other format is named after its file.
Source groups are not imported: layers hidden by a source group stay hidden,
but the group's opacity and blend mode do not apply.
Dropping image files onto the window while a document is open asks whether
to open them or import them this way.

The imported pixels are adapted to this document's kind the way a paste
is: going into a truecolour document always works, while going into an
indexed one needs every incoming colour to be an exact entry in its palette.
If one is not, daubED offers to convert the document to truecolour rather
than matching colours by proximity; declining imports nothing. An image
larger than the canvas asks whether to clip it or expand the canvas to fit.

A Doom picture, flat or Quake texture stores no colours of its own, only
palette indices. Imported into an indexed document it lands **by index**,
with no question asked: its pixels keep their index numbers and take this
document's palette, so a sprite imported into an image on the game's
palette shows in the game's colours. Imported into a truecolour document it
first asks for a palette file, once for all the lumps being imported;
cancelling skips the lumps and imports the rest. Sprite sheets of these
formats work the same way. An index past the end of this document's palette
refuses the import.

## Slicing a sprite sheet

A sprite sheet can be cut into one layer per cell, the first cell (top
left) at the bottom of the stack, which is where an animation keeps its
first frame:

- **Layers > Import Sprite Sheet...** slices a file and imports the cells
  into the open document as new layers, the same way Import from File does,
  so undo takes them all back in one step.
- **Image > Slice into Layers...** slices the open image into a new image,
  leaving the sheet itself untouched. It needs a single-layer image; flatten
  a layered one first.

For a sheet laid out as a grid of equal cells, the dialog describes the
grid either **by cell size** or **by count**
(columns and rows), plus a margin before the first cell and the spacing
between cells. Only whole cells are taken: the readout says how many pixels
are left over at the right and bottom, and a preview draws the grid over the
sheet. **Skip empty cells** leaves out cells with nothing visible in them;
the layers are named after the sheet and numbered by grid position, so
"walk 7" is always the seventh cell even when earlier ones were skipped.
Each cell keeps the sheet's palette; its sprite offsets are not carried,
since they describe the whole sheet rather than any one cell.

![The Slice into Layers dialog cutting a sheet of eight orbs into a 4 by 2 grid, the grid drawn over the preview](images/06-layers-slice-sheet.png)

*By count: four columns and two rows, the grid drawn over the sheet and
the readout confirming eight cells with nothing left over.*

**By detection** is for a sheet whose sprites sit at irregular positions or
differ in size. It reads the background off the sheet's edge (transparent
pixels, or one plain colour such as magenta) and finds each sprite on it.
Pieces no more than **Merge distance** empty pixels apart count as one
sprite, so a detached muzzle flash stays with its gun. Every sprite is
placed in one shared cell as large as the widest and the tallest sprite,
padded with the background, and **Align in cell** says where it sits:
**Bottom centre**, the default, keeps frames standing on one ground line, so
one set of sprite offsets fits them all. Sprites are numbered in rows, top
to bottom, then left to right. Click a box in the preview to leave it out
(stray label text, say) and again to bring it back; the others keep their
numbers.

The dialog opens on the mode and fields it was last accepted with; Cancel
leaves that alone, and left-out boxes are never remembered. A remembered
cell too large for the new sheet starts over at a square as wide as the
sheet's shorter side, and a count with more columns or rows than the sheet
has pixels starts over at one cell.

## Packing frames into a sheet

**Image > Pack into Sheet...** is the reverse: it lays the open image's
frames out as a grid on one new single-layer image, leaving the open image
untouched. The frames are the visible layers, bottom first, so a hidden
layer is skipped just as an animated save skips it; it needs at least two.

Frame 0 goes in the top left cell, then left to right and top to bottom.
You choose the number of columns (the rows follow from it), a margin that
goes around **all four** sides, and the spacing between cells. Every cell
is the full canvas size. For tighter cells, run **Image > Auto-Crop**
first: it trims every layer to the bounds they share, so the cells stay
equal. The margin, the spacing and any cells after the last frame are
transparent; an indexed image whose palette has no transparent colour can
only be packed with no margin or spacing and a column count that divides
the frames evenly.

Each cell holds the layer's own pixels: layer opacity and blend mode are
not carried. Neither are the sprite offsets, since on a sheet they would
describe the whole sheet, nor the frame delays and loop count, since a
sheet is a still image. The readout says when any of these applies. The
dialog remembers the margin and spacing.

Slicing the sheet with the same cell size (the original canvas size),
margin and spacing, through Import Sprite Sheet or Slice into Layers, gives
the frames back in order, with **Skip empty cells** dropping the trailing
fill. A frame with nothing visible in it is skipped too, so for an
animation with a blank frame turn Skip empty cells off and delete the
cells after the last frame by hand.

## Brightmaps

**Image > Make Brightmap...** makes a separate image, the same size as the
visible composite of the source. GZDoom uses the greyscale PNG to brighten
parts of a sprite, texture or flat in dark areas. Black adds no light and
brighter greys add more. The source is left open and the brightmap does not
carry its sprite offsets. Animated images are skipped; use still frames.

- **Palette indices** (indexed images only): toggle swatches or enter ranges
  such as `161, 173-178`. **Use Marked Swatches** takes the marks from the
  Palette panel. **Hot Colours** picks bright, saturated warm colours as a
  starting set. It cannot tell Doom's fire reds from blood reds; adjust the
  set before accepting.
- **Brightness**: pixels at or above **Cutoff** are bright. **Softness**
  fades in below the cutoff rather than making a hard boundary.
- **Selection**: only selected pixels are bright. Feathering carries over.

**White Level** sets the maximum for all three modes. Partially transparent
pixels are dimmer; fully transparent pixels are always black.

Select several still images in the document strip to apply the same answer
to each. Indices are literal, so use images that share a palette if you want
them to mean the same colours. The dialog reports which images will be
skipped. Results are unsaved, with the source file stems as suggested names.
Save a single result as PNG. With several generated images selected, use
**File > Save Batch As...**, the PNG format and the pattern `{name}`.

For GZDoom's automatic matching, put the PNGs in your mod's `brightmaps/auto/`
directory and keep the base graphics' names. Save into a different folder
from the original graphics. Zandronum needs a `brightmap` entry in `GLDEFS`
instead of the automatic folder.

## Blend modes

Twelve modes, grouped by what they do to the base colour:

- **Normal** - the plain default.
- **Darken, Multiply, Color Burn** - each can only darken.
- **Lighten, Screen, Color Dodge** - each can only lighten.
- **Overlay, Hard Light, Soft Light** - contrast-style, combining both
  directions.
- **Difference, Exclusion** - the distance between the two colours.

Opacity and blend mode are truecolour concepts: an indexed document's
pencil writes a palette index directly, with nothing to blend an index
against, so those controls are disabled there with the reason shown.

## Animation: Frame View, onion skin, playback

An animated GIF or APNG opens with one layer per frame. The bottom layer is
the first frame, and a hidden layer is a skipped frame: it stays in the
document but is left out when the animation is saved.

**View > Animation > Frame View** shows only the selected layer, the way that frame
looks on its own, instead of the whole stack. Select another row in the
Layers panel to see another frame. A hidden layer still shows here, so a
skipped frame can be inspected, and the layer's own opacity and blend mode
are not applied, since those describe how it joins the stack.

Frame View changes nothing in the document: no layer is hidden or shown by
it, and it adds nothing to the undo history, so what an animated save
writes is the same with it on or off. It turns on by itself when an
animation is opened, and stays as you left it when you switch between open
images.

### The frame row

While Frame View is on, the Layers panel shows a row of frame controls
under its list:

- **Previous Frame** and **Next Frame** (`,` and `.`, also in
  **View > Animation**) select the frame before or after the one shown. They skip hidden
  layers and wrap around from the last frame to the first. From a hidden
  layer they go to the nearest frame below or above it.
- **First Frame** and **Last Frame** in **View > Animation** select the
  first or last visible frame without wrapping; they can be given keys in
  Preferences > Keybinds.
- The position, such as `3 / 8`, counts only the visible layers. It reads
  `skipped` on a hidden layer.
- The delay box sets how long this frame shows, in milliseconds. A layer
  that never had a delay shows 100 ms, the delay it is saved with. The box
  takes 10 to 65530 ms, in steps of 10. A change
  is one undo step, taken when you press Enter or leave the box, and giving
  a still image's layer a delay makes it an animation. GIF stores delays in
  steps of 10 ms, so any other value is rounded when saved as GIF.
- **Onion Skin** (also **View > Animation > Onion Skin**) shows the neighbouring
  frames faintly under the one being edited: earlier frames tinted warm,
  later frames cool, each farther one fainter than the one before. The
  ghosts are only a view and never change a pixel. How many frames on each
  side, how faint, whether to tint them, and whether the ghosts wrap
  around from the last frame to the first are in **Edit > Preferences >
  Canvas**. The switch itself is not remembered between sessions.
- **Play Animation** starts and stops playback, the same as **View > Animation >
  Play Animation** (see below).

![The Layers panel in Frame View, showing four frames with the frame row under the list reading 3 / 4 and 100 ms](images/06-layers-frame-row.png)

*Frame View on: the frame row under the list steps through frames, shows
the position and delay, and holds the Onion Skin and Play buttons.*

The Layers panel is wider while the row shows, so the whole row fits. With
Frame View off it can be dragged narrow again.

### Loop count

**Image > Animation Properties...** sets how many times the animation
loops when it is saved as GIF, Animated PNG, WebP or `.daub`, from 0
(shown as Forever, loop without end) up to 65535. An animation that never
stated a count opens on 0, which is what it is saved with; clicking OK
without changing it records nothing. A change is one undo step. The item is
greyed out until there are at least two visible layers, so a still image
never becomes an animation this way. Players differ on whether a GIF's count
includes the first play.

### Playback

**View > Animation > Play Animation**, or the frame row's Play button, plays the frames
on the canvas in a loop, each for its own delay. It needs Frame View on and
at least two visible layers. Hidden layers are skipped, as they are when
the animation is saved. A frame
shows for at least 20 ms, even if its delay is shorter, and a layer with no
delay of its own shows for 100 ms. The onion skin is not drawn while playing.

Playback is only a preview: it loops forever whatever the loop count
(Image > Animation Properties) says, and it changes nothing. The selected layer, the Layers panel and the
undo history stay as they were, and the selected layer is what shows again
when playback stops.

It stops when you click the canvas or press Escape (the click does
not paint, and the Escape does not deselect), choose Play Animation again,
select a layer or step to another frame, make any edit, undo or redo,
switch to another image or close this one, or turn Frame View off. It has
no key until you give it one in **Preferences > Keybinds**.

Frame View keeps the frames it shows ready to draw, up to about 1 GB in
all, counting playback's frames and the onion skin's together. On a very
large animation that is fewer than all of them. Playback is slower there,
since the frames farthest from the one showing are rebuilt each time they
are needed instead of kept. The onion skin leaves out its farthest frames
that do not fit rather than slow every redraw; on a 5000x5000 image that
is about ten frames in all, and stepping to the next frame is slower.

While an Adjustments or Effects dialog is showing its preview, Frame View
previews the frame that is showing. The onion skin stays as it was, so for
a palette adjustment on an indexed image the neighbouring frames keep their
old colours until you click OK. Opening the dialog stops playback.

## Undo history

Every edit that changes the document - a stroke, a selection, a geometry
command, a palette edit, a layer operation - is one entry on the undo
stack, reachable through `Ctrl+Z` / `Ctrl+Shift+Z` or by clicking a step
directly in the History panel if one is open. There is no edit path in this
program that bypasses it: if something changed the document, it can be
undone, as long as it is still in the history. The history keeps each
image's last 500 steps, and less when large edits push it past 512 MiB: the
oldest steps are dropped first, and the History panel's first row then
reads "Earlier edits discarded".

![The History panel listing Open and three Brush steps, the last one greyed after an undo](images/06-layers-history.png)

*After an undo the step stays listed, greyed: click it, or press Redo, to
put it back.*

One run over several images (an adjustment or a Recolour Wizard recipe on the
images selected in the strip (Color Lookup runs on the active image only), a whole-image command such as Flip on them, a
macro, Transfer Steps or a script) leaves one undo entry on each image it
changed. **Edit > Undo Across Images** (`Ctrl+Alt+Z`) takes that run back on
all of them at once, and **Edit > Redo Across Images** (`Ctrl+Alt+Shift+Z`)
puts it back; the menu names the run and how many images it will act on.
Pressing it again walks further back through earlier runs, newest first.
Plain Undo and the History panel still work one image at a time, and an
image you have already undone that run on by hand is left as it is. Undo
Across Images is greyed while a moved or pasted piece is still floating,
and when one of the images has been edited since the run: its status tip
names the image, and once you undo that edit there it comes back. Redo
Across Images is greyed the same way when one of the images has been undone
further back than the run, until you redo up to it there. Closing
some of the images leaves it working on the others, as long as two of them
are still open.

Adjustments and effects in the history can also be run again on other open
images: see "Transferring steps you already applied" in
[Macros](08-macros.md). One run over several selected layers transfers as
one step, which runs on the other image's active layer.
