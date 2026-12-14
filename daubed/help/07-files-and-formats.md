# Files and Formats

## PNG

Read and written losslessly: bit depth, palette, transparency (`tRNS`,
including a palette with more than one fully-transparent entry) and
ancillary chunks all round-trip. If the file carries a sprite offset
(`grAb`, below), that survives too. A save is atomic - it writes a
temporary file next to the destination and only replaces the original once
that write has fully succeeded, so an interrupted save cannot leave a
half-written file behind.

An image opened from an RGB or greyscale PNG, which has no alpha channel,
gains one when saved if it now has transparent or partly transparent
pixels; the save dialog says so.

A plain PNG has no frames, so a one-frame animation (a GIF, say) saved as
one keeps its picture but not its frame delay or loop count; when it has a
delay, or loops other than once, the save dialog says so.

## daubED's own format (`.daub`)

The only format that keeps the whole document: layers, nested layer groups,
their opacity and blend settings, the palette and sprite offset. It is a zip
of one PNG per layer and a small manifest. A `.daub` that contains layer groups
needs this version of daubED or later to open. Files without groups still use
the older format version.

OpenRaster also keeps the layer tree, with the limitations below. Flat still
formats save the composite, not the layer tree. Animated APNG, GIF and WebP
save one frame per visible layer; hiding a group skips its layers. They do
not apply a group's opacity or blend to the frames. The save dialog names
losses before writing the file.

## BMP

Lossless for indices and palette colours, and for bit depth apart from a
2-bit image, which BMP has no mode for and saves as 4-bit. What a BMP
cannot hold is a sprite offset, palette transparency, any PNG metadata the
image arrived with, and a frame delay or loop count. The save dialog names
whichever of those the image has, and the rest of a flattened document
survives a round trip through BMP.

## JPEG

An import/export door, not a round trip: JPEG recompresses every pixel and
has no transparency or indexed colour at all, so the save dialog always
shows what it will not carry across, however plain the image. The quality
slider (1-100) trades file size against how much recompression shows,
defaulting to 95 rather than a typical photo editor's lower default, since
this project's images are mostly hard-edged pixel art and sprite work,
JPEG's worst case for visible ringing. The next JPEG save opens at the last
quality chosen, until daubED closes (AVIF and WebP each keep their own), and
**Restore Defaults** returns to the format's default.

## TGA

Lossless for indices and palette colours, the same tier as BMP, though its
colour-mapped mode is 8-bit only, so a 1, 2 or 4-bit image is saved as
8-bit. Like a BMP, a TGA cannot hold a sprite offset, PNG metadata or a
frame delay or loop count, and the save dialog names each one the image
has. A loaded 32-bit colour map's per-index transparency comes across, but
saving always writes a 24-bit colour map, since a 32-bit one produces a
file some other programs refuse to open, so that transparency is a
reported loss on save rather than a gamble taken silently.

## TIFF

Also in the BMP tier: indices, palette colours and bit depth survive, a
sprite offset and palette transparency do not. One difference: a TIFF
colour map always holds a full power-of-two set of entries (16 at 4 bits,
256 at 8), so a shorter palette comes back padded with black. Opening
reads the first page only, and warns when there are more. Saving over a
TIFF that holds several pages, the one just opened included, says how many
it holds before replacing them with this one image. A resolution
(DPI) the file records is dropped with a warning, since daubED does not
read it from a TIFF.
Saving writes one page, indexed at 1, 4 or 8 bits or as RGB or RGBA; a
2-bit image is saved as 4-bit.

## PCX

Lossless for pixels, the way BMP and TGA are, but not for the palette: a
PCX file has no field recording how many entries a palette actually uses,
so it always round-trips as the full 256 (or 16, at the low depths this
program only reads and never writes). No sprite offset and no transparency
of any kind, so the save reports an image's sprite offsets, its alpha, or
its palette's transparent entries as lost whenever it has them.

## GIF and Animated PNG

Both are frame sequences: every frame becomes a layer, in order, each
carrying its own delay. The fidelity bar is the rendered result (what each
frame looks like, its timing, and how many times it loops), not the
byte-for-byte block or chunk stream - a frame that arrived as a delta
rectangle over the last one is composed to a full picture before it becomes
a layer, and saved back out as one. GIF additionally has to fit every frame
onto one shared 256-colour palette. Opening merges the frames' own palettes
into one, with a warning when indices had to be remapped; when they cannot
be merged, the file opens as truecolour instead, with a warning. Saving a
truecolour image as GIF is refused: convert it to indexed first.

A GIF has no place for sprite offsets or PNG metadata. It has exactly one
fully transparent index and nothing partly transparent, so any other
transparent entry, and every partly transparent colour, is saved as solid
colour. Its colour table is always a power-of-two size, so a palette of any
other length is padded with unused entries. The save dialog names
whichever of these the image has. Saving a GIF or an Animated PNG with
every layer hidden is refused, since there is no frame left to write.

## WebP

Always loads as truecolour, alpha included. An animated WebP opens the way
a GIF or Animated PNG does: one layer per frame, bottom layer first, each
carrying its own delay, plus the file's loop count.

A WebP can hold either a still or an animation, so the file name does not
decide which. When the image has two or more layers, or carries animation
data (a frame delay or a loop count), the save dialog has a **Save layers
as animation frames, bottom layer first** checkbox. It starts ticked for an animation and
unticked for a plain layer stack, which is flattened to one picture
instead, and the dialog's warning changes to match as you toggle it. A
single layer carrying a delay or loop count saved unticked becomes a plain
still, and the dialog says that timing is not saved. A save
that asks nothing (a script, say) uses that same starting choice.

Every frame is written as a complete picture, so a saved animation is
larger than one from a tool that stores only what changed between frames,
but it plays back the same, a frame repeated on purpose stays its own
frame, and a lossless save keeps the colour under fully transparent
pixels. Hidden layers are skipped, and per-layer opacity and blend mode
are dropped, as for GIF, and for an Animated PNG of two or more frames;
an animation with every layer hidden is refused. A
frame delay over 16777215 ms, or a loop count over 65535, is saved at that
limit, and the dialog says so.

The dialog also has a **Lossy** checkbox, off by default (lossless is
bit-exact on a truecolour image), with the same 1-100 quality slider JPEG
uses once you tick it; the choice applies to every frame. Until daubED
closes, the next WebP save opens on the last Lossy choice and quality. A save that loses
nothing either way shows no dialog and is written lossless. An indexed document loses its index
identity either way, since WebP has no indexed mode; the save dialog says
so. Neither side of a WebP can be larger than 16383 pixels.

## AVIF

Always loads as truecolour, alpha included; an animated AVIF opens its first
frame. Saving is always lossy here, however plain the image, because the
library daubED saves AVIF through has no lossless mode: colours may shift by
a step or two even at quality 100. Alpha survives exactly. The save dialog
is JPEG's, the same 1-100 quality slider, defaulting to 100 since that
costs very little extra size on sprite art. Colour is always stored at full
resolution rather than AVIF's usual halved colour detail, which would smear
hard pixel edges badly. An indexed document loses its index identity, and
the dialog says so.

Opening or saving AVIF needs Pillow 11.3 or later built with AVIF support;
without it, daubED says so and the other formats are unaffected.

## OpenRaster (`.ora`)

A layer stack, like `.daub`, but written to be opened by other editors
(GIMP and Krita both read and write it) rather than only by daubED. Every
layer becomes an ordinary RGBA PNG inside the zip, so an indexed document
loses its index identity the same way a WebP save does, and a document
using APNG-style animation frames saves as a plain layer stack instead,
both flagged by the save dialog before it happens. Sprite offsets and any
PNG metadata the image arrived with are dropped too, and named the same
way.

OpenRaster keeps nested layer groups but not their lock or collapse state.
It can store isolated blends and full-opacity Pass Through. A faded Pass
Through group saves as an isolated Normal group at the same opacity, which
can change the picture; the save dialog warns about this.

## Colour profiles

Some images say which colour space their numbers are in: an embedded ICC
profile (a PNG's `iCCP` chunk, or the profile a JPEG, WebP, AVIF or TIFF
carries), or a PNG's `sRGB`, `gAMA` and `cHRM` chunks. daubED shows and
edits the stored numbers as they are, the way the Doom engines show them,
and an untagged image counts as sRGB. Opening an image tagged with anything
else, Display P3 say, warns that a colour-managed viewer shows it more
saturated. To have a truecolour image converted to sRGB as it opens instead,
set **Images tagged with another colour profile** on the General tab of
[Preferences](04-keyboard-and-preferences.md#preferences); indexed images
and `.daub` documents are never converted on open.

Layers > Import from File... and Import Sprite Sheet... compare the
imported image's tag with the open image's. When the two differ, the imported colours
are read in the open image's space, and the status bar says so. With the
same setting on Convert, a truecolour image is converted to sRGB as it is
imported, a `.daub` document included (importing never saves it back), as
long as the open image is untagged or sRGB. An indexed image is never
converted on import either, and nor is one whose tag cannot be converted
from (unreadable, or a gamma or primaries value alone).

Saving keeps the tag where the format can hold it. PNG, Animated PNG and
`.daub` keep it exactly. JPEG, WebP (still or animated), AVIF and TIFF keep
an embedded profile, but not a tag made of `gAMA` or `cHRM` alone. BMP,
TGA, PCX, GIF, icons, cursors, OpenRaster and the Doom and Quake lump
formats have no place for one, so for an image tagged with anything but
sRGB the save dialog says the file will be read as sRGB. JPEG, WebP, AVIF
and TIFF leave out a profile that cannot be read, and the save dialog says
so too.

A PNG can attach a greyscale profile only to greyscale pixels, and an RGB
profile only to colour ones. When the two no longer match, the profile is
left out and the save dialog says so first: a greyscale PNG's greyscale
profile once the image no longer saves as greyscale, or an RGB profile
assigned to an image that still does. An RGB profile that is sRGB in all
but name is written as an `sRGB` chunk instead, with nothing to warn about.
A 16-bit or interlaced PNG opens as an 8-bit image and keeps its profile.

To see the tag, change it, or convert the colours to sRGB, use
[Image > Color Profile...](09-changing-the-whole-image.md#color-profile).

## DDS

Read-only: daubED can open a `.dds` texture but never save one, and the
save dialog never offers it as a target. Every shape loads as truecolour
except one 8-bit indexed variant from the Direct3D 8 era, which keeps its
indices and per-index alpha like a PNG's palette and `tRNS` would.

## SVG

Read-only, and one way: opening an `.svg` drawing turns it into an ordinary
single-layer truecolour image once, and the drawing's shapes are gone after
that. daubED never saves one, so Save on an opened drawing asks where to
save it instead.

Each open asks what size to draw it at, starting from the size the drawing
declares (fitted under 10000 pixels a side). A drawing that declares no size
is measured by its contents. One too large to measure to the pixel says
"about", and a line too thin to measure at all says how long it is at
least; either way it opens fitted under the 10000 pixel limit. The width and height stay in the drawing's own proportions; to
stretch it, open it and then use Image > Resize Image. Cancel skips that
file without calling it a failure: opening several files at once reports
"Opened 1 of 2", with nothing listed as could not open. Opening from the
command line, from an addon or from a script never asks and uses the
declared size. Layers > Import from File... and Import Sprite Sheet...
ask the same question.

Opening a drawing needs the `resvg_py` Python package; without it, an SVG
open fails with a message saying so, and nothing else is affected.

Text in a drawing is drawn with the fonts installed on this computer, so a
drawing made with a font you do not have looks different here than where it
was made. A linked image is found beside the `.svg`. For a palette, use
Image > Convert to Indexed after opening.

## Windows icons and cursors

Opening: a file holding several sizes opens its largest, with a warning
naming the ones left out. A cursor's hotspot becomes the image's sprite
offset. An indexed icon stays indexed unless its transparency mask marks
the same palette colour both see-through and solid in different places,
which a palette cannot express; then it opens as truecolour, with a
warning.

Saving writes one image at the image's own size. daubED never makes the
smaller sizes an icon often carries, because shrinking pixel art spoils it;
draw each size yourself if you need them. Neither side may be larger than
256 pixels, and the save dialog says so before it tries (Image > Resize
Image first). An indexed image stays indexed at its own depth (a 2-bit one
becomes 4-bit), with its fully transparent palette colours see-through,
unless its palette has partly transparent colours; then it is saved as a
32-bit truecolour icon to keep them. A truecolour image is always saved as
32-bit with its alpha.

Saving an image opened from a file with several sizes leaves the other
sizes out, and the save dialog names them. Saving over any icon or cursor
file that holds several sizes names the ones that save will remove from it,
whatever image is being saved, including the file the image came from
after a Save As elsewhere. A file written by daubED holds a single size, so
saving over it again names nothing. A `.daub` file remembers the sizes an
image was opened without, so they are still named if you save as an icon
after reopening it.

Whatever is fully transparent is saved as black: every fully transparent
palette colour, and the colour hidden under a fully transparent pixel of a
truecolour image. Windows mixes that colour into whatever shows behind the
icon, so anything but black would tint it. Reopening the file gives black
back, not the original colour, and the save dialog says so when a colour
would change.

An icon (`.ico`) has no place for sprite offsets, so the save dialog warns
that they will be dropped. A cursor (`.cur`) keeps them as its hotspot, the
point that sits under the pointer. A hotspot has to be inside the image, so
offsets outside it (common on Doom sprites) are moved to the nearest edge,
and the save dialog names both the offsets and the hotspot that will be
saved.

## Quake MIPTEX (`.mip`)

A single Quake texture lump. Opening one keeps only the full-size image and
discards the three smaller mip levels stored after it. The lump holds no
colours of its own, so daubED asks for a palette as soon as it opens (pick
Quake's `palette.lmp`); cancel that and the image stays on a grey
placeholder until you use Image > Palette > Load Palette. A texture whose
own name differs from its file name opens with a warning, since saving
takes the name from the file name; rename the file to keep it.

A fence texture, one whose name begins with `{` (grates, railings), opens
with index 255 transparent, because that is how Quake draws it. Every other
texture is fully opaque, index 255 included.

Saving needs an indexed image whose width and height are both multiples of
16 (or a truecolour one going back into its own palette, as a Doom picture
or flat can; see below), and rebuilds the smaller mip levels from the image
by taking every second, fourth and eighth pixel. The texture's name is taken from the file
name (up to 15 characters), so save a fence texture under a name starting
with `{` to keep index 255 see-through. No sprite offset, no other
transparency and no partial alpha survive; the save dialog names whichever
of those the image actually has.

## Quake sprite (`.spr`)

A Quake sprite opens read-only, with every frame as its own layer, frame 0
at the bottom. A frame group's frames are layers too, in file order, named
by where they came from (`frame 2, group frame 1`, `frame 3, angle 4`), so
the layer name's first number is the frame number Quake's own code uses.
The frames differ in size, so each is placed where the sprite's origin puts
it on one canvas big enough for all of them, with the rest transparent. The
sprite origin becomes the document's sprite offsets. Frame View and onion
skin show one frame at a time.

A sprite that is a single frame group opens as an animation, with each
frame's delay taken from the group's timing. Any other sprite has no delays:
Quake's game code picks its frames, or the view angle does for an angled
group.

Like a MIPTEX texture, a sprite holds no colours of its own, so daubED asks
for a palette as soon as it opens (pick Quake's `palette.lmp`). Index 255
is transparent, because Quake always draws it that way in a sprite.

daubED cannot save a `.spr`, so export through another format. A sprite's
bounding radius, beam length and its orientation type are never kept.
Opening one says so when it carries something more that is dropped: an
orientation other than the usual parallel one, a random animation start,
an angled group's directions, or group timing outside a one-group sprite.
It also warns about an angled group that does not hold 8 frames, which
Quake itself refuses. Half-Life and DarkPlaces 32-bit sprites
share the file extension but are not read.

## Build Engine tiles (`.art`)

A Build Engine `.art` file (Duke Nukem 3D, Shadow Warrior, Blood and the
other Build games) is a set of numbered tiles, not one picture, so daubED
opens one tile at a time. When the file holds more than one tile with
pixels, opening it shows every such tile as a thumbnail labelled with its
tile number and size, the same number Mapster32 and a game's `.con` or
`.def` files use; type a number to jump to it. Layers > Import from File...
and Import Sprite Sheet... show the same picker. Empty tiles are left out, so
a gap in the numbers is a gap in the file. The tile opens as a one-layer
indexed image whose layer is named after the file and the tile
(`TILES000 tile 12`). Opening from the command line or a script takes the
first tile with pixels and says which one it took.

![The Open Build Engine Tile picker listing seven tiles numbered 40 to 48, tile 43 selected with its details below](images/07-files-art-tiles.png)

*Tiles 42 and 47 are empty, so they are not listed. The line under the
thumbnails gives the selected tile's animation and offsets.*

The file holds no colours, so daubED asks for a palette straight away,
starting in the `.art` file's own folder: pick the game's `PALETTE.DAT`,
which Load Palette reads too. Index 255 is transparent, as the Build engine
draws it on sprites and masked walls.

The tile's sprite offsets become the document's sprite offsets, measured
the way a Doom picture's are: the engine stands a sprite on the middle of
its bottom edge, then shifts it by the tile's own x and y offsets. Every
tile gets them, wall textures included, since nothing in the file says
which is which.

daubED cannot save an `.art` file, so export through another format. The
tile's animation (its type, speed and the run of tiles it plays through),
the extra bits some games store beside it, and every other tile in the file
are not kept; the tile picker shows them before you choose.

## Doom pictures and flats

Doom's own graphics lumps, extracted from a WAD as files of their own.
Neither stores any colours: its bytes are indices into whatever palette the
game has loaded. So opening one asks for a palette straight away (Doom's
PLAYPAL, or any palette file Load Palette reads; a file holding several
palettes gives its first). Cancel that and the image stays on a grey
placeholder until you use Image > Palette > Load Palette. A palette and a
bit depth below 8 are outside these formats altogether rather than dropped
by daubED: a lump is always 8-bit indices and nothing else.

A **picture** (`.lmp`) is a sprite, wall patch or other graphic. Its sprite
offset lives in its own header and survives a round trip. Its see-through
gaps have no index in the file at all, so they open as palette index 247,
which suits Doom's own palette; Heretic, Hexen or a custom palette may need
a different index kept free, and Preferences > General sets which (see
[Keyboard and Preferences](04-keyboard-and-preferences.md)). Any pixel that
really uses that index opens transparent too. On saving, every pixel whose
palette entry is fully transparent becomes a gap, whichever index it uses,
so more than one transparent index, or a partly transparent colour, cannot
survive; the save dialog says so. A picture can be at most 2048 pixels in
each direction, and its header holds each sprite offset in 16 bits, so an
offset outside -32768 to 32767 refuses the save.

A **flat** (`.flat`) is a floor or ceiling texture: a bare square of
indices with no header, no offset and no transparency, so it opens fully
opaque. Saving needs one of the sizes a flat comes in: 8, 16, 32, 64, 128
or 256 pixels square, or Heretic's 64x65 scrolling flat.

Both save from an indexed image, or from a truecolour one with Image > Save
Back as Indexed ticked (as a lump opened as truecolour is), which goes back
into the palette it came from. Any other truecolour image is refused rather
than matched to the nearest colours, and so is one that now uses a colour
its palette does not hold; if it came from an indexed image, Quantize and
then Convert to Indexed is the way back (see
[Indexed Images and Palettes](03-indexed-images-and-palettes.md)). In a
picture, a fully transparent pixel (one the Eraser cleared, say) is saved
as a gap whatever colour it kept. A flat has no gaps, so a fully erased
pixel there is a colour its palette does not hold, and the save is
refused. A partly transparent pixel still has to match a palette colour
exactly in both.

## Sprite offsets (`grAb`)

Some sprites carry an origin point distinct from their top-left corner -
where the game engine anchors the image when it draws it. daubED reads and
writes this offset (`Image > Sprite Offsets...`, key `O`) and keeps it
exact through every edit that moves pixels, including a flip or rotate,
where the offset moves the same way every other pixel of the artwork does.

![The Sprite Offsets dialog with the origin at 24, 44, its crosshair at the foot of a sprite standing on a pedestal, and the previous frame ghosted in blue three pixels to its left](images/07-files-sprite-offsets.png)

*The Sprite view: click or drag in the preview to place the origin, shown
as the crosshair, or type it in X and Y. Here frame TROOB1 is compared with
TROOA1.*

**Reference** ghosts another open image over this one, so the frames of an
animation, or the rotations of one monster, can be lined up with each other.
Both images hang from the same spot by their own origins, so the ghost moves
with the crosshair as you drag: drag until the art lines up. Pick an open
image to compare every frame against it, or **Previous frame** to compare
each frame with the one before it by Doom sprite name (TROOB1 against
TROOA1, the same rotation only; the first frame compares with the next).
Open the other frames first. **Opacity** and **Tint** set how the ghost
shows, and **Use Its Offsets** gives this image the reference's origin.

**Copy** and **Apply** (also `Image > Copy Sprite Offsets` and
`Image > Apply Sprite Offsets`) copy this image's origin and give it to
another, or to every image selected in the strip at once, one undo step
each. Apply only ever sets an origin: an image with none has nothing to
copy.

The editor's **Preset** list has Top-left, Image centre and Bottom-centre,
then SLADE's seven: Monster, Monster (GL-friendly), Projectile and the four
HUD/Weapon presets (fullscreen, and sitting on the Doom, Heretic or Hexen
status bar). Those seven use SLADE's arithmetic, halves rounded down, so a
sprite set up in either editor lands in the same place in the other. The
**HUD** view places the image on a 320x200 screen with its top-left corner at
minus the offset, the way SLADE's HUD view does. It is not an in-game render:
the engine's own weapon position and weapon bob are not shown. Drag in the
HUD view to move the image on the screen.

Tool keys and `Ctrl+Z` keep working while the editor has focus (with the X
or Y box focused, `Ctrl+Z` undoes typing in the box). `Return` and `Enter`
stay the editor's own, pressing its focused button or closing it, and
`Delete` pressed in the editor never erases the canvas selection.

## Opening a file twice

Opening a file that is already open gives you a second, independent
document, the way Paint.NET does, whether it arrives through Open, Open
Recent, a drop or the command line. Each copy has its own layers and its
own undo history. Both still point at the same file, so saving both writes
to that one file and whichever you save last wins.

If you would rather not get copies, tick **Switch to the open copy instead
of opening the file again** under Preferences > General: opening a file
that is already open then makes the open copy the active document. A
Build Engine `.art` file is the exception: the open copy holds one tile, so
opening the file again still asks which tile you want when it has more
than one. The setting
governs opening only. Save As can still land on a file another open
document holds.

## Saving several images at once

**File > Save Batch As...** writes several open images in one go, each
named from a pattern, for a set whose names differ only by a number or a
letter. A choice at the top picks **Selected images** or **All open
images**, each showing how many; Selected starts chosen when two or more
images are selected in the strip, and is greyed otherwise. Images hidden
behind a collapsed group are left out either way. Each image is saved as
if you had used Save As on it: it moves
to its new name, keeps its group and goes into Open Recent.

![The Save Batch As dialog renaming eight imp walk frames to TROOA1 to TROOH1 with the pattern TROO{A}1](images/07-files-batch-save.png)

*Eight frames named by `TROO{A}1`: the list shows each current name beside
the one it will be saved as, before anything is written.*

The pattern is ordinary text with these tokens in it:

| Token | Becomes |
| --- | --- |
| `{n}` | a number, counting up from **Numbers start at** |
| `{n:3}` | the same number padded with zeros to 3 digits (1 to 9) |
| `{A}` or `{a}` | a letter, upper or lower case, counting up from **Letters start at** |
| `{name}` | the image's current file name, without its extension |
| `{{` and `}}` | a literal brace |

Counting follows the order of the images in the strip, so drag them into
order there first. Letters run from A to Z only: Doom's sprite frames past
Z include `\`, which a file name cannot portably hold, so a batch that would
need more than the letters left is refused rather than wrapped. The Doom
frames `TROOA1` to `TROOH1` are the pattern `TROO{A}1` over eight images,
and a texture set `BRICK01` to `BRICK12` is `BRICK{n:2}`.

**Format** is the extension every image gets, or **Same as each image**,
which keeps each one's own format (PNG for an untitled image or one from a
format daubED cannot write). The extension is always added after the
pattern, so `X{A}.png` saved as BMP gives `XA.png.bmp`.

The list shows each image's current and new name before anything is
written. OK stays greyed, with the reason below the list, while two images
would get the same name, a name is the file of another open image or of a
document group member, a name differs from the image's own only in case,
a name holds a character Windows or macOS cannot use, ends in a dot or a
space, or is a name Windows reserves for a device (`CON`, `PRN`, `AUX`,
`NUL`, `COM1` to `COM9`, `LPT1` to `LPT9`, with any extension), the
folder does not exist, or the letters run out. Files that already exist are
counted and asked about once. A name longer than 8 characters is noted,
since it will not fit a WAD lump name. JPEG, AVIF and WebP each ask their
own settings once; the losses every other format causes are asked about
together in one question, by format, with images that lose the same things
listed together. The WebP question has no animation checkbox: each image
is saved the way a WebP save of it would start out, an animation as
frames and a plain layer stack flattened.

An image the chosen format refuses (a truecolour image as GIF, say) is
skipped and the rest are still written. When the batch ends, a box lists
every image that was not saved and why, under "Not saved:".

## Before you convert or import something else

Not every format is a safe round trip: an import-once format (JPEG, for
example) has no fidelity guarantee the save dialog would be lying about.
Only `.daub` keeps everything; PNG keeps a single picture's pixels, palette
and offsets but flattens layers, and BMP, TGA, TIFF and the Doom lumps keep their pixels
but not everything else a document can carry. Whatever the
format, the save dialog says plainly what it will not keep, so read what it
says before trusting a re-save.

The same goes for animation timing. PNG, BMP, JPEG, TGA, TIFF, PCX, AVIF,
icons, cursors, Doom pictures and flats and Quake MIPTEX all save a still,
so a one-frame animation (a GIF, say) saved to any of them keeps its
picture but not its frame delay or loop count. When it has a delay, or
loops other than once, the save dialog says so, and it always does for a
one-frame Animated PNG, whose animation chunks are dropped either way.
