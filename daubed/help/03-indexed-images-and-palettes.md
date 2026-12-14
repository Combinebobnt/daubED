# Indexed Images and Palettes

daubED treats indexed and truecolour images as genuinely different kinds of
document, not one internal representation with two import formats. This
page is about why, and what it costs to move between them.

## Indices are authoritative

An indexed pixel is a number - a lookup into the document's palette - and
daubED never quietly turns that number into a colour and back. Painting,
selecting and every other edit on an indexed document writes and reads
indices directly.

This matters because a palette can hold **duplicate colours**, including a
colour that is repeated at both an opaque entry and the transparent one. If
edits worked by colour and were requantised back to an index afterwards, a
pixel could land on the wrong duplicate by proximity alone - turning a hole
in a sprite opaque, or an opaque pixel transparent, with nothing to show it
happened. Keeping indices as the thing that is actually stored and edited is
what rules that out.

## Transparency can be more than one entry

A palette's alpha comes from its own per-entry table, not from a single
"the transparent index" flag. Some files carry two fully-transparent
entries, or a real partial-alpha ramp rather than one on/off value; daubED's
palette model keeps all of that rather than collapsing it to a scalar.

## Creating an indexed image from scratch

Pick **Indexed** in the File > New dialog. Because the palette is what makes
an indexed image what it is, daubED will not invent one for you: supply it
either from a file (a WAD's PLAYPAL, another PNG's own palette, or any
palette file Load Palette reads, below) or by copying it from an image you already have open.

The background is the palette's white entry when you ask for white and the
palette has an exact one, and its transparent entry otherwise. A palette with
no transparent entry at all is still usable, but the dialog will say what that
costs: the background is opaque colour 0, and **new layers cannot be added**,
because there is no index that composites as empty for a blank layer to hold.

## Loading a different palette

**Image > Palette > Load Palette...**, also the Palette panel's **Load...**
button beside Swap and Sort, reads a palette from a file (a WAD's
PLAYPAL, a raw `.pal`, a JASC `.pal` from Paint Shop Pro, a GIMP `.gpl`, an
Adobe `.act`, another PNG's own palette, a Paint.NET `.txt`, or a Build
Engine `PALETTE.DAT`), lets you pick a block when the file holds several,
and asks what loading it should mean:

- **Attach (keep indices)** changes what each index means and moves no
  pixel. That is right when the image was drawn for the new palette already,
  and wrong when it was drawn for a different one: every pixel keeps its
  number and so shows whatever colour the new palette holds there. Attach
  refuses a palette too short for an index the image or the piece you are
  moving uses. Attach is the default. When the new palette has no
  transparent entry, the dialog warns that the index transparent now will
  become opaque colour.
- **Remap (nearest colour)** moves every pixel to the nearest colour in the
  new palette, which is how a sprite drawn for one PLAYPAL is retargeted to
  another. The pixels and the palette change together, in one undo step. A
  shorter palette is fine here, since moving onto fewer colours is part of
  what Remap is for.

**Remap keeps transparency by index, never by colour.** Every index that is
transparent in the image stays transparent at the same number, even when the
new palette has no transparent entry at all, as a PLAYPAL never does: that
entry is made transparent in the result, the new palette's own colour there
goes unused, and no opaque pixel is allowed to land on it. If the new palette
is too short to have that index, Remap refuses and says so. A colour that is
identical at the same number in both palettes keeps its number, so remapping
onto a lightly edited copy of the same palette does not shuffle pixels
between duplicate colours. Partly transparent pixels become fully opaque,
because remapping matches colour only.

**Dither** and **Amount** (Remap only, both greyed under Attach) mix
neighbouring colours of the new palette, so a colour the new palette lacks is
approximated rather than replaced by one flat substitute. Dither picks how:

- **None** (the default) sends every colour to its single nearest match, and
  greys Amount, which has nothing to set.
- **Ordered** lays a fine regular pattern between neighbouring colours. It is
  quick on any size of image, and leaves a visible crosshatch. Its strength is
  scaled to how closely spaced the new palette's own colours are, so one
  Amount means roughly the same on any palette.
- **Floyd-Steinberg** and **Atkinson** are error diffusion: each pixel's
  colour error is passed on to the pixels after it, which gives the organic,
  grain-like mix sprite work usually wants. Atkinson passes on only three
  quarters of the error, so it keeps more contrast on a small palette.

Amount is how strongly the chosen method mixes, from 0 (no mixing at all,
the same as None) to 100 (the method's full strength, and the default). Error diffusion never
pushes colour into a transparent hole or off a colour that is unchanged at
its own number, so a sprite's edge stays clean and a lightly edited palette
only moves the pixels whose colour really changed. It works through every
pixel in turn, so on a large image a progress bar appears, and Cancel leaves
the image and the undo history exactly as they were.

The dialog reopens on the last mode, Dither and Amount you pressed OK on,
until daubED closes and even after an undo, and on the last block too when
it is the same file. **Restore Defaults** returns to Attach, None and full
Amount.

Before you press OK the dialog says what the load will cost: a bit depth
promotion, any index kept transparent, and how many pixels change colour. The
count is for the undithered result, so with any Dither method on, a few more
pixels may change than it says.

A `.pal` can be either a raw 768-byte block or JASC text; daubED tells them
apart by looking inside, so either kind loads. An `.act` that records a
colour count loads only that many colours, and its transparent entry, if it
names one, loads transparent. A file that is damaged, lists no colours, lists
more than 256, or holds a value above 255 is refused with a message saying
what is wrong, except that a Paint.NET `.txt` keeps its first 256 colours and
pads a shorter list with white.

## Saving a palette to a file

**Image > Palette > Save Palette As...** writes the open image's palette to
a palette file, for use in another program or in a Doom tool. The image
itself is unchanged, so nothing is added to the undo history. The format
follows the file type you choose in the dialog:

- **Raw palettes** (`.pal`, `.lmp`): exactly 768 bytes, PLAYPAL layout. A
  plain `.pal` is saved this way.
- **JASC palettes** (`.pal`): Paint Shop Pro's text format. Choose this file
  type in the dialog to get JASC rather than raw under the same extension.
- **GIMP palettes** (`.gpl`), named after the image.
- **Adobe colour tables** (`.act`), with the real colour count and one
  transparent entry.
- **Paint.NET palettes** (`.txt`), which keep every entry's alpha. Paint.NET
  itself shows only the first 96 colours of a palette.

Not every format can hold everything a palette carries. Raw, JASC and GIMP
palettes have no transparency, so transparent and partly transparent entries
are saved as their opaque colour. An `.act` keeps one transparent entry, the
lowest-numbered one, and saves any others as opaque. A raw palette is always
256 colours, so a shorter one is padded with black. When something is lost,
the status bar says what after the save. A file name with no extension
takes the one belonging to the file type chosen in the dialog, and one with
an extension no palette format uses is refused rather than guessed at.

## Recolouring palette entries

Double-click a swatch in the Palette panel (**Recolour Entry...**) to give
that one entry a new colour. Every pixel using the index follows and no
index changes, so this is how you put new colours into a paletted image
without converting it.

On an indexed image a left click on a swatch selects it as the drawing
entry and a right click sets the secondary entry. With the swatches focused,
the arrow keys walk the grid as it is shown, Return opens Recolour Entry on
the selected swatch, and `X` (**Swap Colours**, also the panel's **Swap**
button) exchanges the two entries.

To change several at once, mark them first: Shift-click a swatch to mark
the run from the selected one to it, Ctrl-click to add or remove a single
swatch. **Image > Palette > Recolour Entries...**, also the panel's
**Recolour...** button, then changes every marked
entry in one undo step, by setting them all to one colour, shifting them by
a hue, saturation and lightness amount, colorizing or tinting them the way
the Colorize and Tint adjustments
([The four recolouring adjustments](#the-four-recolouring-adjustments)) do to a whole palette, or filling
them with a shade ramp. **Set all to** replaces each entry outright, alpha
included, so it can make a transparent entry opaque; the other modes keep
every entry's own alpha.

![The Palette panel with a run of ten green swatches marked](images/03-indexed-palette-dock.png)

*A run marked with Shift-click: the selected swatch has the black and white
border, the rest of the run a blue one.*

**Ramp from ... to ...** fills the marked entries with even steps between
two colours, which is how a pixel-art shade ramp is built without setting
each entry by hand. It starts from the run's own two ends, so accepting it
straight away evens out everything in between and leaves the ends as they
were; change either end, or press **Swap** to run it the other way. The
ramp runs in index order across the marked entries, one step per entry even
where the marked set has gaps, and each entry keeps its own transparency, so
a run over the transparent index leaves it transparent. It needs at least
two marked entries, and is greyed with one.

**Aim at a target**, below the Shift by sliders, sets those three sliders
for you: drag or type the Hue, Saturation or Lightness the marked
entries' **Average** (or **Median**) should have, which ticks it, or fill
them with **Use Current**, **Pick from Image** or **Choose Colour...**, and
press **Aim** (or Return in a target). The targets start at what the
entries measure, and the row names which entries it measures. Aim selects
Shift by, saying so when another mode was selected, and moves its sliders so
the marked entries land there. Each entry counts by how many pixels use it, so a colour the sprite
is mostly made of has the most say; when none of the marked entries is in
use yet, each counts once and the row says so. Transparent entries are not
measured. The figures beside it always read Shift by's sliders, whichever
mode is selected.

**Image > Make Brightmap...** can also use marked swatches to make a separate
greyscale GZDoom mask. See [Brightmaps](06-layers-and-history.md#brightmaps).

## Sorting the palette

There are two different kinds of sort, and only one of them edits the image.

- **Sorting the view** changes only the order the Palette panel shows the
  swatches in. The panel's **Sort** button sets it for the image in front
  of you, and **View > Palette Display > Default Palette Order** sets the
  order every newly opened image starts in. The choices are file order, Hue, Luminance,
  Saturation, and three two-step orders (Hue then Luminance, Luminance then
  Hue, Saturation then Hue). The file is never touched.
- **Image > Palette > Sort by Hue, Sort by Luminance and Sort by
  Saturation** reorder the palette itself and renumber every pixel to
  match, as one undo step. The image looks exactly the same, but its saved
  indices do not: that matters to anything that reads the indices against
  its own palette, a Doom lump for one, since a lump stores no palette of
  its own. **Sort by Current View Order** makes whatever order the panel is
  showing the palette's real order in the same way.

## Favourite colours

The strip below the palette in the Colour dock holds up to 256 favourite
colours. It is not a palette: it belongs to daubED rather than to any image,
shows the same colours whichever image is open, and is kept between runs.
Changing it is never an edit to the image, so nothing is added to the undo
history. The first run starts it with 32 colours filling the two default
rows: a grey ramp from black to white and a transparent swatch, then eight
hues bright on top and half as bright below, and a row of skin, brown,
green and blue tones. The colour picker offers the same colours as its
starting swatches. Once you change or clear them, your own collection is
what comes back next time. **More... > Load Stock Set > Starter** brings
them back at any time. To start every launch from those 32 instead, turn off **Keep
favourite colours between runs** in Preferences > Appearance. Your changes
are still saved while it is off, so turning it back on brings them back.

The strip shows two rows unless you change **Favourite palette rows** in
Preferences > Appearance, and scrolls to reach the rest. You can also drag
the bar between the palette and the strip: it moves a whole row at a time,
from one to eight, and the number you leave it at becomes the preference.
The strip always shows that many rows. They come from the palette while it
has room, then from the Tools panel, which scrolls if it runs short, and a
high number makes the smallest size the window can be taller. With few
columns the swatches are big, so a short Colours dock may show fewer rows
there and scroll to the rest.

Each row holds 16 swatches unless you change **Favourite palette columns**
in the same place. The swatches grow and shrink with the dock's width
instead of moving, so a colour keeps its row and column and a run you have
put in order stays in order; only a dock too narrow for that many swatches
puts fewer in a row. At one or two columns the swatches stop growing at a
size the window can always fit, leaving space at the right. **Auto** keeps
the swatches one size and fits as many
in a row as the width allows.

- **Add** puts the current drawing colour in the strip: the selected palette
  entry on an indexed image, the primary colour on a truecolour one. It goes
  just after the favourite you last clicked and becomes the selected one, so
  adding several in a row builds them up in order; with none selected it
  goes on the end.
- **Set** changes the favourite you last clicked to the current drawing
  colour. To take a colour from the image into a chosen slot, click the slot,
  sample the colour with the Picker tool, then press Set (or Add, to put it
  after the slot instead).
- **Remove** takes out the favourite you last clicked.
- **More...** opens a menu with the rest:
  - **Load Favourites...** replaces the strip with the colours of any palette
    file Load Palette can read, each colour once, in file order. If that
    would discard different favourites it asks first, with Cancel the
    default.
  - **Load Stock Set** replaces the strip with one of the sets daubED comes
    with, asking first in the same way: Starter (the colours a first run
    starts with), Hue Wheel 32 (twelve hues, bright and half as bright),
    Classic 32 (eight hues in vivid, light and dark, and a grey ramp), DawnBringer 32 (the
    pixel artist DawnBringer's palette), and more themed sets of 32 and 48
    colours. **Starter 48: Soft & Natural** is Starter with a third row of
    muted and soft colours; at the default two rows the strip scrolls to it,
    or set **Favourite palette rows** to three to see all 48 at once.
  - **Save Favourites As...** writes every favourite to a palette file. A
    Paint.NET `.txt`, the default, keeps every colour exactly, alpha
    included. GIMP, JASC and Adobe files cannot keep all of the alpha, and a
    raw `.pal` also pads to 256 entries with black; for those daubED says
    what will not be kept before writing, and Cancel writes nothing.
  - **Import Colours...** appends a palette file's colours instead, skipping
    ones already there. Once the strip is full the rest are left out, and
    the status bar says how many.
  - **Clear Favourites** empties the strip, and it stays empty next run.
    Favourites have no undo, so it asks first, with Cancel the default.

A file with several palettes asks which one to use. A Paint.NET `.txt` is
read at its own length, so a short one adds no padding colours. Load
Favourites, Save Favourites As, Import Colours and Clear Favourites can each
be given a key in Preferences > Keybinds, and the key works with the menu
closed.

Left click a favourite to make it the primary colour, right click for the
secondary. On a truecolour image every favourite works. On an indexed image
one works only when the palette holds **exactly** that colour, alpha
included, and it then selects that palette entry; a near match is not good
enough, since picking the closest entry would be the requantising described
at the top of this page. A favourite that does not match is greyed, and
clicking it says why on the status bar. Hovering any favourite shows its
colour and, on an indexed image, the entry it selects.

Double-click a favourite to change it in the colour picker; OK puts the new
colour in that slot, Cancel leaves it alone. Drag a favourite to move it: a
bar between swatches shows where it will land, and letting go anywhere off
the strip, or over rows scrolled out of sight, leaves it where it was.
Pressing a favourite to drag it also picks it as your drawing colour, as a
click does. Set, Add and the picker all refuse a colour
another favourite already holds, since the strip never holds one colour
twice, and the status bar says so. Editing and dragging work with no image
open; Add and Set need one, for its drawing colour.

## Previewing light, fog and palette cycles

**View > Palette Display > Light Preview** and **View > Palette Display >
Palette Cycle** change how the canvas draws an indexed image, never the image itself: no pixel or palette entry
moves, nothing is added to the undo history, and saving writes exactly what
it would with both off. Both live in the **Palette Preview** panel, which
opens tabbed with History when you turn either on. Closing that panel turns
both off, so the canvas never stays lit or cycling with nothing on screen to
say so. Both need an indexed image with a 256-colour palette, and are greyed
on anything else.

**Light Preview** shows the image as a Doom-engine software renderer lights
it, one light level (a **Row**) at a time. Row 0 is full brightness and
higher rows fade further towards the dark (or the fog colour). The **Source** is either:

- **Computed from palette**, which fades every colour towards the **Fade
  colour** the way the engine builds a fogged or coloured sector's table,
  then picks the nearest palette colour for each. A black fade is plain
  darkness; a coloured one is fog.
- A light table loaded with **Load...** from a WAD (its COLORMAP, a Hexen
  FOGMAP, and any Boom colormaps between `C_START` and `C_END`), a pk3
  (`colormap` and `fogmap` at the top level and anything in `colormaps/`),
  or a raw colormap lump. In Doom's own 34-row COLORMAP, row 32 is the
  invulnerability inverse. The file is only read, never written.

A table is applied to this image's own palette numbers. If the WAD or pk3 it
came from has its own PLAYPAL and that differs from the image's palette, the
panel says so, since the rows were built for other colours.

![The Palette Preview panel with Show lit on, row 12 of a computed table and a blue-grey fade colour](images/03-indexed-preview-dock.png)

*The Palette Preview panel showing a computed fog: Light at row 12 fading to
a blue grey, with the Cycle controls below.*

**Palette Cycle** rotates a run of palette entries on the canvas: each entry
in the run shows the colour of the next one, one step at a time. Set the run
with the two index boxes, or mark a run of swatches in the Palette panel and
press **Use marked swatches**, which only works while the palette is sorted
by index, since otherwise a run of swatches is not a run of entries.
**Play** steps at the chosen **Speed**, in steps per second; **Step back**
and **Step forward** move one step at a time, playing or paused, and the
phase shows how far round the run is. **Reverse** rotates the run the other
way. No Doom-family engine cycles a palette (animated flats and textures
are separate pictures shown in turn), so this is for designing such an
animation as a rotation of colours before drawing its frames.

With both on, the cycle runs under the lit row. Frame View, a floating
selection and an open Adjustments or Effects preview are drawn the same way,
so nothing on the canvas shows unlit colours beside lit ones. The cursor
colour readout,
the palette swatches and the histogram still show the image's own colours,
not the previewed ones.

The panel remembers the loaded source, table and row, the fade colour, the
cycle speed and the run between sessions. Whether light or cycle is on is
not remembered: both start off. Reverse is not remembered either.

## Baking a light level or a translation into the pixels

Light Preview only shows a row. **Adjustments > Apply Colormap** keeps it:
it writes the row into the indices of the active layer (or the selected
layers), inside a selection if there is one, as one undo step, for
pre-darkened texture variants, fogged decals and status-bar art. Opened from
the menu, it starts on whatever the Palette Preview panel is showing: the
same loaded table and row, or the same computed fade. A **computed** table
is rebuilt from the palette of the image it runs on, so a preset or macro
step used on another palette gives that palette's fade. A **loaded** row is
kept as its 256 indices, so it applies with no file open; such a step shows
as "Held row N (no file loaded)" until you pick a table again.

**Adjustments > Apply Translation** does the same for a ZDoom
`Translation`, pasted as modders write it in DECORATE:
`"112:127=96:111", "128:143=[255,0,0]:[64,0,0]"`, quoted or bare, with or
without the `Translation` keyword. Each clause is `start:end=` followed by
an index range (`96:111`), a colour range (`[r,g,b]:[r,g,b]`), a desaturated
range (`%[r,g,b]:[r,g,b]`, factors 0 to 2), a colourisation (`#[r,g,b]`) or
a tint (`@amount[r,g,b]`); later clauses win where they overlap. Pick the
engine the mod targets, since the two step ranges differently: Zandronum
steps in fixed point and drops the fraction, UZDoom rounds an index range to
the nearest index (both drop the fraction of a colour range), so the same
text can land one index apart. Numbers read as the engines read them: `0x70`
is hex and a leading zero is octal (`010` is 8). Quote each clause on its
own: the engines apply only the first clause inside one quoted string, so a
string holding two is refused rather than baked differently from the game. Zandronum has no `#` or
`@` clause, and the dialog says so. A colour clause picks the nearest
palette entry from 1 to 254, as both engines do. A named or numbered
standard translation (`Ice`, `1`) is the engine's own table and is refused.
The engines first renumber through their own palette (which moves the
transparent colour to index 0); daubED does not, since an image's indices
are literal.

![The Apply Translation dialog holding one clause that maps a green ramp onto an orange one](images/03-indexed-apply-translation.png)

*Apply Translation with one clause pasted in. The line under Preview says
whether any pixel would change its transparency; here none would.*

**Neither changes what is transparent.** A pixel on a transparent index, or
on a stray index past the palette's end, keeps it, which matters because
Doom's own rows send the usual transparent 247 to an opaque entry. When a row or a
translation would send a visible pixel onto a transparent or partly
transparent entry (seventeen of Doom's 34 rows send something to 0), or the
reverse, **Onto transparent** decides: **Nearest same-alpha colour** takes
the closest entry with the pixel's own transparency (on an image transparent
at 0, Doom's black 247 stands in for black 0 with no visible change), and
**Leave unchanged** keeps the pixel's index. The dialog counts the pixels
this affects, and the status bar repeats the count after OK.

While either dialog is open, the panel's Light (and, for Apply Translation,
Cycle) is turned off, so the preview is not lit twice. Cancel turns them
back on. After Apply Colormap's OK Light stays off, since the pixels now
carry the light; after Apply Translation's OK they come back. Opened from
the Effect Brush's Settings, either keeps them off until its window closes,
then turns back on the ones that were on, except Light after an OK from
Apply Colormap's menu item while the window was open. Nothing is turned back
on if you hid the panel meanwhile, since that would show it again.

## Converting between kinds

Both directions are in the Image menu: **Image > Convert to Truecolour** and
**Image > Convert to Indexed**.

**Indexed to truecolour is always allowed and always lossless.** Every
entry's colour and alpha carries across exactly, including a palette
shorter than 256 entries or one with more than one transparent index.

With several images selected in the document strip, either conversion can
run on all of them. Convert to Truecolour skips images already in that mode.
Convert to Indexed uses each image's own remembered palette, and reports
refusals without opening a dialog for each image. To choose a palette for
an image without one, convert that image on its own.

**Truecolour to indexed is exact-match by default, and then refuses rather
than guessing.** If a document was converted from indexed and is converted back
with nothing else touching its colours, this always succeeds onto the same
palette. But if something has nudged a pixel's colour since (a paint stroke,
Hue/Saturation, any other colour edit) and it no longer matches an entry
exactly, conversion refuses outright and says how many pixels do not match,
rather than picking the nearest colour on your behalf. That refusal is
deliberate: nearest-colour matching is exactly the proximity mistake the
section [Indices are authoritative](#indices-are-authoritative) describes. Erasing is the one edit that does not refuse:
fully transparent pixels go to the palette's transparent entry, and a
palette with none gains one at the end when it holds fewer than 256
entries, which the status bar announces.

**A truecolour image that never had a palette** (a foreign PNG, an ORA, a
WebP, or a New Image made in truecolour) can be converted too. Convert to
Indexed then asks where the palette comes from:

- **This image's own colours**, the default when there are 256 or fewer.
  The palette is exactly the colours the image uses, so nothing changes on
  screen. Every fully transparent pixel shares one transparent entry,
  whatever colour was left under it. With more than 256 colours this choice
  is greyed and names the count.
- **From a file**: any palette Load Palette can read, with a Block choice
  for a file holding several.
- **From an open indexed image**: that image's palette.

The dialog reopens on the last source, Match, Dither and Amount you pressed
OK on, until daubED closes and even after an undo. A palette from a file is
the copy read then, not read again; a source no longer on offer (an image
since closed, or own colours now past 256) opens on the default.
**Restore Defaults** returns to the source the dialog first offers (the
image's own colours when they fit), with no file held, Exact, Dither None
and full Amount.

![The Convert to Indexed dialog on its own colours, showing 119 swatches and "Converts exactly"](images/03-indexed-convert.png)

*Convert to Indexed on an image with 119 colours: its own colours fit, so
the line under the swatches says it converts exactly.*

**Match** decides what happens to a colour the palette does not hold:

- **Exact**, the default: nothing moves. The line under the preview says
  whether the conversion will succeed and, if not, how many pixels have no
  exact entry, and OK stays greyed until it would. When choosing Nearest
  colour would get past the refusal, the line says so.
- **Nearest colour**: a fully opaque pixel with no exact entry moves to the
  nearest fully opaque entry, and the line says how many pixels and colours
  will move. A pixel the palette does hold keeps its entry and is never
  dithered. **Dither** and **Amount** are the same choices Load Palette's
  Remap offers (None, Ordered, Floyd-Steinberg, Atkinson), and the two error
  diffusion methods show a progress bar you can cancel. A partly transparent
  pixel with no exact entry still refuses, with its count, because which
  way its alpha should go is your call: run Adjustments > Alpha > Alpha
  Threshold first to make every pixel fully opaque or fully transparent.

With the image's own colours as the palette, Match is greyed, since that
conversion is exact anyway.

Fully transparent pixels go to the palette's transparent entry, whichever
match you pick, and an opaque pixel never lands on it by being near its
colour. A palette with none, as a PLAYPAL never has one, gains one at the
end when it holds fewer than 256 entries: the preview shows it, the line
says so, and the status bar repeats it once converted. A full 256-entry
palette with no transparent entry refuses them under Exact. Under Nearest
colour its entry at the **Doom picture transparent index** (Settings,
General, 247 unless you change it) becomes transparent instead, keeping its
colour unused, the same way Remap keeps an image's holes. Cancelling the
dialog changes nothing. If a shape or a moved piece is still waiting to be
placed, OK places it first, and the image's own colours are then counted
again with it included.

**An indexed image does not blend its layers**, so Convert to Indexed
refuses while any layer, hidden ones included, has an opacity below 100% or
a blend mode other than Normal. The message names the topmost such layer
and how many others there are, and no palette is asked for. Set each one
to 100% opacity and Normal in the Layers panel, which can change how the
image looks, or, with more than one layer and no animation frames, run
Image > Flatten Image first to keep the look in a single layer. Flatten is
not suggested for an animation, since it would merge every frame into one
still. A layer group with its own opacity or blend mode refuses the same
way; set the group to 100% opacity and Pass Through.

**Quantize** (Effects menu) is the way back from a refusal: it snaps every
colour on the active layer (or each selected layer), inside any selection,
onto the nearest entry of its own former palette, skipping the transparent
entry so an opaque pixel can never land on a hole by proximity. It changes
colour, not alpha. Run it over every layer with nothing selected before
Convert to Indexed and the exact-match conversion will succeed, unless a pixel
is partly transparent, because every pixel is now, again, one of the
palette's own colours. Quantize only works on a document that carries a
former palette (one that was converted from indexed), since a document that
never had one has no palette to quantise onto. For such a document, choose
Nearest colour in Convert to Indexed instead, as above, or convert onto its
own colours.

**An indexed file can also be opened as truecolour**, which is a preference
rather than a conversion you ask for each time (see *Keyboard and
Preferences*). A file opened that way is edited in truecolour but still
written back into its own palette when you save, so the file on disk stays
indexed. **`Image > Save Back as Indexed`** is where that per-document
choice is shown and changed: ticked means the next save puts the image back
in its palette, unticked means the next save writes it as truecolour. It is
available on any truecolour document that came from an indexed one, so you
can also tick it on a document you converted yourself with Convert to
Truecolour. It applies to that one document, not to the preference, and it
changes only how the file is encoded, never the pixels you are editing.

## Effects that write indices directly

![The index-writing effects, each run on one indexed test image](images/03-indexed-index-effects.png)

*Each run on the same indexed test image; Extremes Gradient is pictured under Stylize on the whole-image page.*

**Clouds** (Effects menu) generates on an indexed document without
converting it. You name two palette indices as the endpoints, and *Ramp*
fills with the whole inclusive run between them, in the direction you named
them: that works because naming both ends is itself the claim that they
bracket a shade ramp, so nothing has to be guessed from the palette.
*Dither* writes only the two endpoints, ordered, and no third index. Either
way the palette is untouched and no colour is invented. One consequence
worth knowing before you pick the endpoints: if the run between them spans
the transparent index, the cells that land on it come out as holes. Clouds
does not step over that index, because quietly substituting a nearby one is
the proximity mistake this page opens by warning about.

On both indexed and truecolour images, **Noise** picks the pattern. *Value*
is the original Clouds noise; *Perlin* and *Simplex* make smooth clouds.
*Cells* gives stone or scales, and *Cell edges* traces the borders for a
crackle texture. **Fractal** stacks the pattern as-is (*fBm*) or folds it
into marble-like veins (*Turbulence*) or bright ridges (*Ridged*).
**Tileable** wraps the noise at the canvas edge, not the selection edge. Simplex
ignores Tileable; use Perlin for a smooth repeating texture.

**Add Noise** (Effects > Noise) works the same way round on an indexed document,
and is the other half of the pair: Clouds fills, Add Noise perturbs what is
already there. You name two palette indices, and only pixels whose index
already lies in the run between them are jittered; everything else is left
byte for byte as it was. The jitter is clamped back into that run, so no
colour from outside it can appear, and the palette itself is never rewritten.
Two things worth knowing before you reach for it. The amplitude is scaled to
the length of the run you named, so one Intensity setting means the same
proportion of the available range whether the run has eight entries or
eighty: on a short run the default Intensity of 16 is close to inert, and
indexed work generally wants 50 to 100. A run that spans the transparent index
can move pixels onto it (punching holes) or off it (filling holes).

**Structure** controls how the grain clusters: **Off** for fine grain,
**Blocks** for angular patches, **Organic** for rounded ones, and **Stretched**
for directional streaks. The **Cells** tab opens up when you choose a
structure. Set its amount, size range, within-cell variation and edge softness
there. The size range describes how far cells can reach before neighbouring
cells clip them; the endpoints can be entered in either order. **Stretch
X:Y** appears only in Stretched mode: below 100% pulls vertically, above it
pulls horizontally. **Grain** holds Coverage, Seed, and either Colour
saturation or the two palette indices. The same Seed reproduces the same
pattern at the same canvas coordinates; a new Seed is picked each time you
open Add Noise normally.

Try **Film grain**, **Sensor noise**, **Blotchy grain**, or **TV grain** in the
Preset menu. Factory looks keep the Seed and the palette run you picked. On a
truecolour layer, Add Noise preserves alpha and leaves fully transparent pixels
untouched.

**Extremes Gradient** (Effects > Stylize) shades along your shape without
changing transparency. Pick **Low index** and **High index** on the **Output**
tab, in either order. The ramp uses existing entries in that run, but each
pixel only switches to an entry with exactly the same alpha. If none match,
that pixel keeps its original index. Transparent pixels stay untouched even
if the ramp includes a transparent entry. The source index does not have to
lie inside the run. At less than 100% **Strength**, ordered coverage chooses
which pixels take the new index.

**Scatter Colours** (Effects > Noise) picks rather than perturbs: it replaces
a random share of pixels (the **Density**) with values drawn from a pool you
list, each with a weight, so an entry weighted 2 turns up about twice as
often as one weighted 1. On an indexed document the pool is palette indices,
written as they are, so nothing is requantised and index 4 can land right
beside index 200; on a truecolour one it is RGB colours. The dialog shows
whichever list the open image uses, and a preset keeps both. A fully
transparent pixel is left alone unless you tick **Onto transparent**;
"transparent" here means any palette entry with alpha 0, not only the one
the file names. A pool entry that is itself an alpha-0 index punches
holes, as you asked it to. An index past the end of the open palette is
marked in the list and skipped, and the other entries share its picks.

Grid, Checkerboard, Stripes and Maze (**Effects > Render**) write the palette
indices you enter without changing the palette. Two entries that look the same
still write distinct indices, and a transparent entry writes transparency. An
index past the end of a destination palette writes its last index; the preset
or macro keeps the original number for use on other palettes.

## Most adjustments run in palette space on an indexed document

An adjustment like Hue/Saturation, Curves or Invert Colours does not touch 65,000
pixels on an indexed image - it recolours the (at most 256) palette entries
once, and every pixel using them updates for free, with the indices
themselves never touched. This is also why such an adjustment cannot be
scoped to a selection on an indexed document: a selection narrows which
pixels an edit reaches, and a palette recolour has no pixels of its own to
narrow. It is greyed with that reason under a selection, rather than
applied to the whole image with a warning.

**Threshold** is an exception: it reads each selected pixel's palette entry,
then writes one of two exact indices without editing the palette. Brightness
and RGB leave transparent source indices alone; Alpha includes them. The
written index brings its own opacity, including full transparency. See
[Threshold under Tone](09-changing-the-whole-image.md#tone).

## Curves, and why its Alpha mode is greyed here

**Curves** (`Adjustments > Tone > Curves...`) remaps each channel through a curve
you draw.

![The Curves dialog with an S-shaped RGB curve over the image's histogram, its controls numbered 1 to 6](images/03-indexed-curves.png)

*An S curve on R+G+B, raising contrast on a dull image.*

1. **Mode** chooses which channels the curves apply to: RGB, Luminosity (one
   curve over perceived brightness, with hue kept, and saturation too unless
   a colour is pushed brighter than it can hold), HSV, CMYK, or Alpha.
2. **Channel** picks the curve on show (R+G+B is below).
3. **Style** chooses straight segments between your points or a smooth
   interpolation, and the smooth one is monotone: it will not bulge past a
   point you placed and then flatten against the top or bottom of the range.
4. **Undo** and **Redo**, below.
5. The graph: click it to add a control point, drag to move it, right-click
   to remove it.
6. **Reset Channel** clears just the curve on show. Each channel keeps its
   own curve, so switching mode never reinterprets a curve you drew for a
   different one.

Behind the graph, a faint histogram shows how many of the pixels Curves
will change sit at each input level, so you can see where the image
actually is before bending the curve there: Red, Green and Blue each in
their own colour, R+G+B the three together, and Luminosity their
brightness, with fully transparent pixels left out and HSV, CMYK and Alpha
showing a plain graph.

In RGB mode the **Channel** list starts with **R+G+B**, and that is where
the dialog opens: one curve that edits Red, Green and Blue together, for an
overall tone change. It shows Red's curve. If Green or Blue holds a
different one, those are drawn faint in their own colours behind it, and
the line under the graph says which differ while the pointer is off it. The
first edit there (a drag, a new or removed point, or Reset Channel) sets all
three to the result, overwriting what Green and Blue held; one Undo brings
the three back. For an overall tone curve that keeps each colour's hue and
saturation, use Luminosity mode instead. Whichever channel you last looked
at is where the dialog opens next time, until you quit.

**Undo** and **Redo**, at the right end of the Mode row, step back and
forward through your edits to the curves without closing the dialog: each
drag, added or removed point, mode or style change, Reset Channel and
Restore Defaults is one step. They answer the same keys as **Edit > Undo**
and **Edit > Redo** (`Ctrl+Z` and `Ctrl+Shift+Z` unless you have changed
them). The image's own undo history is untouched while the dialog is open,
since nothing reaches the image until you press OK.

On an indexed image Curves recolours the palette. **Its Alpha mode is greyed
there, with that reason on the entry**, and
this is the one part worth knowing rather than discovering: an indexed
palette's alpha column *is* its transparency chunk, so a curve over it would
change which entries are transparent and could put holes through the image.
Convert to Truecolour first if that is genuinely what you want.

The canvas previews the curve live as you drag, without touching the
document: nothing is written and no undo step is added until you press OK,
and Cancel leaves the image exactly as it was. That holds in Alpha mode too,
on a truecolour image.

## The four recolouring adjustments

![The recolouring adjustments, each applied to one test image](images/03-indexed-recolouring.png)

*Each recolouring adjustment applied to the same truecolour test image.*

**Colorize** sets one hue and saturation across the whole image while
keeping each colour's lightness, so a grey sprite becomes a coloured one and
a coloured sprite is brought to a single tone. That is what makes it
different from Hue/Saturation, which rotates each colour's own hue by a
delta and so preserves the differences between them.

**Tint** blends every colour toward one chosen colour instead. It washes
contrast out rather than preserving the ramp, which is the reason it sits
beside Colorize rather than being folded into it.

**Greyscale**, the adjustment other editors call Black and White,
converts to a full range of greys by perceptual luma, so pure red
becomes 76 rather than the 128 a lightness-based conversion would give.
That weighting is what keeps a saturated sprite's shapes readable: red,
green and blue all have the same lightness, so a lightness-based conversion
flattens them into one near-uniform grey.

**Greyscale Mix** is the same conversion with a slider for each hue
range: Reds, Yellows, Greens, Cyans, Blues and Magentas. Each slider
brightens or darkens that hue in the grey result, as an offset from the
chosen method's grey; under Rec.601 luma, all six at 0 is exactly
Greyscale. +100
adds that hue's full share of brightness, and a colour between two ranges,
such as orange, answers to both of them. Greys never move. Use it to keep two colours apart that would otherwise land on
the same grey, and run Colorize afterwards to tint the result.
Method picks the grey: Rec.601 luma is the default and matches Greyscale.
Luminance measures brightness in linear light, so saturated colours, green
most, come out lighter (pure green becomes 220 rather than 149).

**Sepia** gives the image a warm monochrome tone, made by one of three
methods. Tone curve, the default, warms Greyscale's grey gently and keeps
the image's brightness. Classic matrix is the familiar photo sepia, brighter
and yellower, with highlights going cream. Colorize tones Greyscale's grey
with a fixed orange-brown. Intensity blends back toward the original image,
whichever method is chosen.

Colorize and Tint are also offered on marked entries alone, through
Image > Palette > Recolour Entries (see "Recolouring palette entries"
above), when you want to recolour part of a palette rather than all of it.
