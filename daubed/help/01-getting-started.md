# Getting Started

The short version: open or create an image, pick a colour, draw, save.

![The daubED window with a sprite open on the canvas](images/01-getting-started-window.png)

*The menus and tool options run along the top above the open images; tools
and the palette sit on the left, history and layers on the right.*

## Open or create an image

- **File > Open** loads an existing image. How much of each format survives
  a round trip varies, and [Files and Formats](07-files-and-formats.md) goes
  through them one by one; a format that cannot carry something says so
  when you open or save it.
- **File > New** asks for a size and a colour mode, then builds a blank
  canvas. Truecolour needs nothing else; indexed needs a palette, from a file
  or copied from another open indexed image. Preferences > General sets the
  size and background the dialog opens on, unless you tick its box to open
  it on your last answer instead.
- **File > Open Recent** lists the last files you had open, 10 unless you
  change it on Preferences > General. Its **Clear Recent Files** item at the
  bottom empties the list.

![The New Image dialog set to Indexed, copying its palette from an open image](images/01-getting-started-new-image.png)

*New Image for an indexed image: the palette copied from an image already
open, shown swatch by swatch before OK.*

Opening more than one image adds it to the document strip above the canvas;
click a thumbnail, or `Ctrl+Tab` / `Ctrl+Shift+Tab`, to switch between them.
The active thumbnail's border is highlighted, and dragging a thumbnail
reorders the strip. When the strip holds more thumbnails than fit, the mouse
wheel scrolls it sideways anywhere over it, not only over its scrollbar;
Shift+wheel moves it a strip's width at a time. Right-click a thumbnail or
a group chip for a menu covering that image or group: save, close, copy its
path, open its folder, and grouping itself (add to or remove from a group,
rename, collapse a group to one chip or expand it again, delete the
grouping, or close every image in a group at once).

The **Window** menu holds the same group commands for the active image's
group: New Group, Add Image to Group, Remove Image from Group, Rename Group,
Delete Group, Close Group and Collapse Group. A group is remembered after
its images are closed, so **Window > Open Group** (or Open Group on a group
chip) opens every member of a group that is not already open, and says
which files it could not find. Delete Group only forgets the grouping: no
image is closed and no file is touched.

Ctrl-click adds or removes a thumbnail from the selected images without
switching the canvas; the active image stays selected. Shift-click selects
the visible range from the active image, and Ctrl+Shift-click adds that range.
A plain click selects just that image; dragging a selected thumbnail keeps
the selection. Collapsed groups' hidden images are never batch targets.
Use **File > Close Selected Images** or right-click one of the selected
thumbnails and choose the counted Close item. It asks once about unsaved
changes; `Ctrl+W` still closes just the active image. New Group, Add Image
to Group and Remove Image from Group also take the selected images and
skip untitled ones.

With several images selected, an adjustment, effect or saved macro asks
whether to run on them all, just the active image, or cancel. Answering
This Image Only also leaves only the active image selected, so the next
command does not ask again. Escape on the canvas or in the strip, and
Window > Deselect Other Images, also return to one image; with a selection
on the canvas, the first Escape on the canvas clears that and the second
the images. A settings dialog opens once for the whole run. Undo stays
separate on each image, and Edit > Undo Across Images takes the whole run
back at once.
A run on them all uses each image's active layer; with several layers
selected in the active image, This Image Only runs on those layers, and the
question says so.
The Image menu's size and shape commands do the same (see
[Changing the Whole Image](09-changing-the-whole-image.md)).
File > First Image and Last Image jump to the ends of the strip and can be
given keys in Preferences > Keybinds.

## Pick a colour

For a **truecolour** document (RGBA), the Colours panel holds a primary and
a secondary colour. Left-click drags paint with the primary colour, right-click
with the secondary; the swap button (or `X`) exchanges them.

The panel's sliders and hex box set exact values. For a colour wheel, click
**Wheel** beside the hex box, or double-click a swatch: the Colour Wheel
panel opens as a tab beside Layers, on whichever swatch is active. Dragging
on the wheel changes that swatch as you go, with value and alpha sliders, the
hex box and a Recent row beneath. There is nothing to press OK on: paint
straight away, adjust, paint again. Clicking the wheel leaves the keyboard
with the canvas, so tool keys keep working; typing a value and pressing Enter
hands it back too. Its own two swatches pick which colour it edits, the same
as clicking one in the Colours panel. If you float the Colour Wheel panel, it
is a window of its own and takes the keyboard when clicked; click the canvas
to give it back. To take a colour from the image instead, use the Picker
tool (`K`).

![The Colour Wheel panel: primary and secondary swatches, the wheel, hex, value and alpha, and a Recent row](images/01-getting-started-colour-wheel.png)

*The Colour Wheel panel, floated, editing a blue primary colour.*

Recent keeps the last ten colours you settled on for this session: one entry
per wheel drag or slider release, per typed value, or per run of arrow clicks
or scroll steps once you pause, not one per mouse move or step.
Click a Recent swatch to use it. Reset in the Colours panel puts both swatches
back to the defaults set in Preferences.

Recolouring a palette entry, the default colours in Preferences and editing
a favourite still use the colour picker dialog: a wheel beside exact R, G, B,
H, S, V and alpha values and an `RRGGBBAA` hex box, with the old and new
colours shown over a checkerboard so transparency is visible. Nothing changes
there until you press OK; click the old colour to go back to it. It also shows
Recent, Defaults and Favourites swatch grids under the wheel, each captioned
with its name. Click a swatch to try it, or double-click to accept it; a
changed colour kept with OK joins Recent too.

For an **indexed** document, there is no separate drawing colour: the Palette
panel's selected entry *is* what a pencil stroke writes. Click a palette
swatch to choose it. See [Indexed Images and Palettes](03-indexed-images-and-palettes.md)
for why the two document kinds work differently here.

## Draw

Pick a tool from the Tools panel or its key (`P` for Pencil, `B` for Brush,
and so on - see [Tools](02-tools.md) for the full list), then click or drag
on the canvas. Every edit is undoable through `Ctrl+Z` / `Ctrl+Shift+Z`, or
the History panel if one is open.

## Draw from a reference image

**View > Panels > Open Reference Image...** shows the Reference panel (a tab
beside Layers) and asks for a picture to keep in view while you draw: a
painting, a photo, a concept sheet, any file daubED opens, at any colour
depth. It is never part of your image: no layer, no undo step, nothing
saved. You can also drop image files on the panel. Every picture you add
stays in the panel's list, so you can switch between them; Remove takes the
shown one off. The list is remembered from one session to the next, and a
file that has since gone is dropped from it. An animation shows its first
frame.

The mouse wheel zooms the panel's view, the middle button pans, and **Fit**
shows the whole picture again. Click the picture to take its colour as your
drawing colour, or right-click for the secondary; dragging keeps picking.
In an **indexed** image the pick is the nearest palette entry (never a
transparent one), and the status bar names the entry and, when it is not an
exact match, the colour it was nearest to. The Picker tool on the canvas
still picks from your image only.

![The Reference panel: the list with Open and Remove, a hue wheel picture with a pick ring, Fit, and the On canvas, Opacity, Size and Offset controls](images/01-getting-started-reference.png)

*The Reference panel, floated, showing a truecolour picture with the last pick ringed.*

**On canvas** draws the reference on the canvas as well. **Under the image**
shows it wherever your image is transparent, for tracing a sprite;
**Over the image** lays it on top, best at a low opacity. **Size** fits it
inside the image (it follows a resize) or draws it at **Actual pixels**, one
reference pixel per image pixel, and **Offset** moves it, in image pixels.
It is drawn on the image itself, not on the tile copies, and only while the
Reference panel is open: close the panel and the canvas shows your image
alone again.

## Look around

The View menu holds the zoom commands: **Zoom In** (`Ctrl++`), **Zoom Out**
(`Ctrl+-`), **Actual Size** (`Ctrl+0`, one image pixel per screen pixel)
and **Fit to Window** (`Ctrl+B`). Zoom runs from 1/32 up to 64x.
**Zoom To...** jumps straight to a level: pick one from its list or type a
percentage such as `800`, `800%` or `8x`. Zoom moves in fixed steps, so a
value between two steps lands on the nearest one and the status bar says so.
Clicking the zoom percentage in the status bar opens it too. **Centre
Image** puts the image back in the middle of the canvas without changing
the zoom. The middle
mouse button pans, and the mouse wheel scrolls, zooms or resizes the tool as
[Keyboard and Preferences](04-keyboard-and-preferences.md) describes.

**Pixel Grid** rules a line between image pixels, off until you tick it,
and only drawn from 400% zoom upward, where there is room between pixels to
see it.

**Rulers** runs a ruler along the top and left of the canvas, counted in image
pixels from the image's top-left corner: the same numbers the status bar's
position shows. Past the left and top edges the numbers go negative, and the
image's own span is shaded differently from the space around it. The pixel
under the pointer is marked on both rulers. Over the tile copies the numbers
keep counting across them rather than repeating for each one. Unlike
Pixel Grid, the choice is remembered between sessions.

**Ruler Steps** (in the View menu, or right-click a ruler) numbers the
rulers in steps of 1, 2, 5 and 10, or in powers of two so the labels fall on
texture and flat sizes like 64 and 128. The numbers are still image pixels,
the same ones the status bar shows. Steps of 1, 2, 5 and 10 are the default,
and the choice is remembered.

**Aspect-Corrected View** draws every pixel at the shape an old game's
screen gives it, so sprites and status bar art can be judged at the shape
the game shows them. **Pixel Aspect**, just below it in the View menu, picks
the shape:

- **320x200 on 4:3**, the default: pixels 1.2 times taller than wide, the
  way Doom and the other 320x200 games stretch them onto a 4:3 screen.
- **256x224 on 4:3**: pixels 1.17 times wider than tall, as 256x224
  consoles show them.
- **160x200 on 4:3**: pixels 1.67 times wider than tall, as 160x200 modes
  such as C64 multicolour show them.
- **Custom...** asks for a pixel's width and height, each 1 to 16, anywhere
  from four times taller than wide to four times wider than tall.

Picking a shape turns the view on; turning the view off keeps the shape for
next time. It changes only what the canvas shows: the image, what is saved
and the history are untouched, and thumbnails and dialog previews stay
square. The brush outline, selection outline and handles stretch with the
image, so they still cover what they act on. The zoom percentage is the
pixel's short side: a tall pixel is the zoom wide and stretched taller, a
wide one is the zoom tall and stretched wider. While the view is on, the
zoom readout in the status bar adds the shape, such as `(1.2 tall)` or
`(1.67 wide)`, and both the view and the shape are remembered between
sessions.

How the stretched side is drawn follows **Zoom smoothing** on the
Preferences dialog's Canvas tab. A pixel's long side (its height when tall,
its width when wide) comes out a whole number of screen pixels only at some
zooms. Under Auto, the default, the other zooms blend the one screen row or
column where two image pixels meet, as long as the long side is at least 3
screen pixels and the short side is a whole number of screen pixels or at
least 2.5; otherwise they draw hard rows or columns of uneven size
instead, since a blend that small would hide some one-pixel lines entirely;
and the steps Auto already smooths (125%, 150%, 175%, 250% and 350%) stay
smoothed. Nearest draws hard rows or columns at every zoom, uneven except at
the whole ones, and Smooth smooths the whole image. On an ordinary screen at
320x200's shape, rows are whole at 250%, 500%, 1000%, 2000% and 4000%, 100%
and 200% draw hard rows, and the other zooms from 300% up blend. At
160x200's shape, columns are whole at 300%, 600% and the other multiples of
300%, 100% draws hard columns, and the other zooms from 200% up blend. A
high-density screen has more screen pixels per image pixel, so there the
whole zooms, and the ones too small to blend, are different ones.

`View > Panels` shows or hides each part of the window: **Show Toolbar**,
**Show Tool Options** (the strip of the active tool's options), **Show
Document Strip** and every panel. **Reset Panel Layout** puts the toolbar,
strips and panels back where a fresh install has them, leaving the
window's own size and position alone.

**View > Colour Readout** picks whether the status bar shows the colour
under the pointer as RGB or HSV; Preferences > Appearance and the button
beside the readout change the same setting.

**Wrap Tool Options** (`View > Panels`) is on by default: when the active
tool's options do not fit across the window, the tool options strip grows
onto more rows and pushes the canvas down, so every option stays in reach.
Turned off, the strip keeps one row and hides the options that do not fit
behind an arrow button at its end. The strip folds that way regardless while
it is docked at the side of the window or floating on its own.

`View > Tiling` sets how the image tiles: **None**, **Horizontal**,
**Vertical** or **Both**. Horizontal shows copies of the image to its left
and right, Vertical above and below, and Both on every side, so a seam that
will not tile cleanly is visible while you work rather than only after
exporting into a game engine. A stroke, shape, line, text, fill or gradient
that runs off a tiled edge continues at the opposite one, so a texture paints
seamless, and painting on a copy paints the image itself. Over a copy, the
status bar names the image pixel shown there, with its position greyed to say
it is a copy, the Picker picks that pixel, and a `Ctrl`+click with the Clone
Stamp sets its source on that pixel. Tiling starts at None every time daubED
opens.

**Show Tile Copies** (on by default) hides the copies when you want the
room: painting still wraps without them. **No Overpainting** makes the
copies for viewing only: painting stays on the image and nothing wraps.
Both choices are remembered between sessions.

`View > Mirror > Mirror Horizontally` and `View > Mirror > Mirror Vertically`
repeat what you
paint across a mirror line: left and right, top and bottom, or into all four
corners with both on. A line on the canvas marks each mirror line while its
toggle is on, starting on the image's centre. Drag the small triangle at
either end of a line to move it, for a figure that does not sit in the
middle of the image, and `View > Mirror > Centre Mirror Lines` puts both
back.
[Tools](02-tools.md#mirror-painting) lists which tools mirror and the few things that are
not. Both toggles start off every time daubED opens.

`View > Tiling > Tiling Settings...` repeats a stroke at a smaller interval
than the image instead, shifts the rows for brickwork, and with Copies across
and Copies down limits a stroke to a short run of copies.
[Tools](02-tools.md#tile-painting) has the detail.

`View > Animation > Frame View` shows one layer on its own, as one frame of an
animation; [Layers and History](06-layers-and-history.md) has the detail.

## Save

`Ctrl+S` saves in the file's own format; `Ctrl+Shift+S` is Save As, which
opens on the format the image was opened or last saved in (a new image, or one
opened from a format daubED only reads, opens on `.daub`). Saving
is atomic - a crash partway through a save cannot leave a half-written file
behind, and daubED's own `.daub` format is the only one that keeps every
layer, since most other formats have to flatten the image first (a warning
names what a save into one of those would lose, before it happens).

`File > Save All` writes every open image with unsaved changes, each in its
own format. It asks first, listing the images it is about to write in strip
order; one with no file to go back to (a new image, or one opened from a
format daubED cannot write) is marked, and Save All stops to ask where it
goes. Cancel writes nothing. Save All has no default key; give it one in
**Preferences > Keybinds**.

Quitting with two or more images unsaved asks once, listing them: **Save
All**, **Discard All** (which asks a second time, since it cannot be undone),
or **Review Each** to answer for each image in turn. With one image unsaved,
the quit asks about just that one.

## If something goes wrong

If daubED hits an error it cannot handle, it writes a crash report and shows
it to you, with the traceback, your version and system details, and a log of
what this session had done. Nothing is sent anywhere: the report is a text
file on your own machine.

Reports are kept in `daubED/crashes` inside your configuration directory
(`~/.config` on Linux, `~/Library/Application Support` on macOS, `%APPDATA%`
on Windows), and the dialog names the exact path. Set `DAUBED_CRASH_DIR` to
put them somewhere else. If the program dies too hard to show anything, the
report appears the next time you start it instead.

**Help > Session Log** shows that same log at any time, whether or not
anything has gone wrong, and **Help > Diagnostics** shows the version and
system block on its own. **Help > View Licence** shows the full licence
daubED is released under, the GNU General Public License, version 3 or later.

The log lists each edit by the name it has in the History panel, each undo,
redo and History jump, files opened, saved and closed, and the tool and
image you switched to. Warnings and errors are coloured and also start with
`WARNING:` or `ERROR:`, so the level survives a copy and paste. A line
repeated straight after itself is counted rather than written again, as in
`Edit: Pencil (x12)`.

**Help > Perf Trace** is for when daubED feels slow on your machine. Nothing
is recorded until you tick **Record**; from then on each stroke, effect,
undo, open, save, stretch of repainting and freeze gets a line saying where
its time went, and the window shows them as they arrive. Closing the window
keeps recording; untick Record to stop. Type a note and press **Add Marker**
(or Enter) to say what you were doing, then **Copy All** or **Save As** the
text into a bug report. Starting daubED with `DAUBED_PERF_TRACE=1` set
records from the start, so opening a file at launch is traced too, and
`DAUBED_PERF_TRACE_FILE` set to a file path also writes every line to that
file as it is recorded, in case the program freezes before you can copy it.
