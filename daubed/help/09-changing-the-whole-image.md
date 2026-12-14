# Changing the Whole Image

The Image menu changes an image's size and shape. The Adjustments and
Effects menus change its colours or its pixels. Each command is one undo
step.

## Size and shape

Every Image menu command below works on every layer at once, and carries
the selection and the sprite offset along with the pixels, so a flip or a
rotate moves the offset the way it moves the artwork (see
[Files and Formats](07-files-and-formats.md)). To flip, turn or offset one
layer alone, leaving the selection and the sprite offset where they are,
use the Layers menu's forms of those commands (see
[Layers and History](06-layers-and-history.md)).

- **Crop to Selection** (`Ctrl+Shift+X`) cuts the image down to the
  rectangle around the selection.
- **Auto-Crop** (`Ctrl+Alt+X`) cuts it down to the smallest rectangle holding every
  pixel that is not fully transparent, on any layer, hidden ones included.
  An image with nothing in it is refused rather than trimmed to nothing.
- **Resize Image...** (`Ctrl+R`) resamples to a new size, in pixels or as a
  percentage, optionally keeping the aspect ratio. Pick a **Resample**
  mode:
  - **Nearest Neighbor** copies pixels: hard edges, no new colours.
  - **Bilinear**, **Bicubic** and **Lanczos** blend neighbouring pixels,
    each a little sharper than the one before, Lanczos with slight ringing
    beside hard edges.
  - **Supersampling** averages every pixel each result pixel covers. It is
    the cleanest way to shrink a photo-like image; enlarging, it is the same
    as Bilinear.
  - **RotSprite** is for pixel art: it smooths stair-steps and keeps
    1-pixel lines joined, using only colours already in the image. The
    image's own edges and corners stay square.

  An indexed image can use Nearest Neighbor or RotSprite, the two that only
  copy pixels; the other four are greyed, since blending palette indices
  would invent colours the palette lacks. Transparent pixels never darken
  the edges of what they surround.

  A resize that takes more than a moment shows a progress bar, and
  **Cancel** leaves the image as it was, with nothing added to undo.

  ![The Resize Image dialog doubling a 64x64 image to 128x128 with Nearest Neighbor](images/09-whole-image-resize.png)

  *Resize Image doubling a 64x64 image: with Maintain aspect ratio on, the
  Height follows the Width.*

  Resize Image and Canvas Size reopen on the last answer you pressed OK on,
  until daubED closes, even after you undo it. A size in **Percent** is
  reused as it was; a size in **Pixels** is reused only on an image the size
  it was applied to (which is the image again after an undo), and any other
  image opens on its own size. A choice the image cannot take, such as
  Bilinear on an indexed image, opens on the default instead. **Restore
  Defaults** puts the dialog back to the image's own size.
- **Canvas Size...** (`Ctrl+Shift+R`) changes the canvas without resampling.
  A 3x3 anchor chooses where the existing image sits (the chosen square
  shows a marker, and arrows on its neighbours point the way the canvas
  grows or shrinks), and the new area is filled with transparency or, on a
  truecolour image, the primary or secondary colour, white or black. An
  indexed image fills with its transparent index only, so growing one whose
  palette has no transparent entry is refused.
- **Offset...** slides the image, and whatever falls off one edge comes back
  on the opposite one. **Half** slides it by half its size both ways, which
  brings the four corners together in the middle, so a texture's tiling
  seam sits where you can paint it out. **View > Tiling > Both** shows
  whether it worked. It reopens on the last amount applied (Layers > Offset
  Layer keeps its own), cut down to fit a smaller image; **Restore
  Defaults** returns it to 0, 0.
- **Flip Horizontal**, **Flip Vertical**, **Rotate 90 Clockwise**
  (`Ctrl+H`), **Rotate 90 Anticlockwise** (`Ctrl+G`) and **Rotate 180**
  move pixels without resampling them at all.

### Several images at once

With several images selected in the strip, the commands above, **Flatten
Image** and the sprite offset editor's **Move to...** presets ask whether to
run on them all, just the active image, or cancel. Each image gets its own
undo step, and the status bar counts how many changed and how many
refused, naming the first image that refused and why. **Edit > Undo Across
Images** takes the whole run back on every image at once (see
[Layers and history](06-layers-and-history.md)).

- **Flip**, **Rotate**, **Auto-Crop** and **Flatten Image** work on each
  image as they would alone. Flatten Image is available when any selected
  image has more than one layer; an image with only one is left alone.
- **Crop to Selection** uses the active image's selection rectangle for
  every image, cut down to each image's own edges, which suits a set of
  animation frames sharing one size. An image that rectangle misses
  entirely is refused and left as it was.
- **Resize Image** and **Canvas Size** open once, measured against the
  active image, by the same rule as a single image. **Pixels** gives every image exactly that size; **Percent** scales
  each image by the same percentages. When the images differ in size the
  dialog says so. If any selected image is indexed, only the choices that
  work on an indexed image are offered (Nearest Neighbor or RotSprite, and
  the transparent fill), and an indexed image with no transparent entry is
  refused if its canvas would grow. Cancelling a resize partway keeps the
  images already done and stops there.
- **Offset** slides every image by the same amount, wrapping in each
  image's own size; **Half** means half of the active image.
- A sprite offset preset is worked out from each image's own size, so
  **Monster** lands at the foot of every sprite. Numbers typed or dragged in
  the editor still change only the active image.

## Image Statistics

**Image > Image Statistics...** opens a small window of numbers about the
image: the minimum, maximum, mean, median and standard deviation of red,
green, blue, alpha and luma (brightness), then the mean, median, darkest,
brightest, most saturated and most common colours, and how many distinct
colours (on an indexed image, how many palette entries) are in use.

![The Image Statistics window: a table of channel figures, then colour swatches with their values](images/09-whole-image-statistics.png)

*Image Statistics for a colourful truecolour image.*

- It counts the image as it will be saved: hidden layers are left out and
  blend modes are applied. With **Frame View** on, it counts the frame on
  show instead. It does not follow playback.
- With a selection, only the selection counts; a feathered edge counts each
  pixel by how strongly it is selected. Deselect to see the whole image.
- Fully transparent pixels are not counted, since their colour cannot be
  seen; the window says how many were left out.
- The mean and median colours are worked out channel by channel, so they
  need not appear anywhere in the image. The others are real pixels.
- Click a colour's swatch to make it your drawing colour, or right-click
  (or Shift-click) for the secondary colour. On an indexed image the mean
  and median are not palette entries, so they cannot be picked.
- It updates as you edit while that is quick. On a large image it says
  **Out of date** instead; press **Refresh** to recompute. **Copy** puts
  the whole report on the clipboard as text.

## Sprite Check

**Image > Sprite Check...** opens a panel that lists likely mistakes in the
active layer, the kind that are easy to leave in a sprite and hard to spot
at normal size, and boxes each one on the canvas. It changes nothing by
itself: the image stays as it is until you press **Fix** or **Fix all**.
The panel is tabbed with History; **View > Panels > Sprite Check** shows or
hides it too.

![The Sprite Check panel beside an orb sprite, its four findings boxed on the canvas and the selected pinhole's box highlighted](images/09-whole-image-sprite-check.png)

*Sprite Check on a small sprite with four mistakes planted in it. The
selected finding's box is drawn in the highlight colour.*

Each rule is a row with a box to tick, its count, and its findings under
it, each a **Warning** or an **Info**:

- **Stray pixels** (Warning): a speck of 3 pixels or fewer, touching
  nothing else, beside a piece of the sprite at least 10 times bigger.
  Pixels that touch only at a corner count as joined. When there are more
  than 5 such specks, the row says how many in one line instead ("which
  looks deliberate", as spatter and sparks are), with no boxes and no Fix.
- **Pinholes** (Warning): a see-through gap of 4 pixels or fewer with
  opaque pixels all round it, 2 pixels deep on every side. A gap open to
  the outside, or within 2 pixels of the image's edge, is not counted.
- **Semi-transparent pixels** (Info): pixels neither fully opaque nor fully
  see-through. On an indexed image that means pixels on a palette entry
  with partial alpha. These have no Fix: **Alpha Threshold** is the tool
  for them.
- **Orphan pixels** (Info): a pixel whose eight neighbours are all opaque
  and none of them its own colour.
- **Doubled corners** (Info): an extra pixel where a 1-pixel line turns,
  which thickens the corner and can go without breaking the line. A
  square corner, as on a box, is left alone.

The last two describe the clean, flat-colour style of hand-pixelled art,
and on art shaded pixel by pixel nearly every pixel would count. So they
run only when at least 80% of the opaque pixels have a pixel of their own
colour above, below or beside them; otherwise their rows read
**skipped: this layer is shaded pixel by pixel**. Colours are compared as
shown, so two palette entries with the same colour count as one.

- It checks the active layer as a whole, ignoring any selection: with
  **Frame View** on, the frame on show. A hidden layer is checked too, and
  the line above the list says **(hidden)**. With a layer group selected it
  says **Select a layer to check it**.
- It checks again by itself shortly after each edit, but only while the
  panel is on show, not while it sits behind the History tab. On a large
  image it says **Out of date** instead and takes its marks off the canvas;
  press **Check Now**, which can be cancelled. **Image > Sprite Check...**
  always checks at once.
- Double-click a finding, or select it and press Enter, to centre the
  canvas on it at the current zoom.
- A rule lists at most 200 findings, then **...and N more**; the canvas
  still boxes every one.
- **Fix** mends the selected finding; a rule's **Fix all** mends every
  finding of that rule that has a Fix, listed or not. A stray speck is
  cleared to transparent, a pinhole filled with the colour most common
  around it, an orphan given its neighbours' most common colour, and a
  doubled corner given the colour on its outer sides. Where there is no
  one colour to use (two colours tie, a corner's outer sides differ, or an
  indexed palette has no see-through entry to clear to), that finding has
  no Fix, and its tooltip says why.
- Each Fix or Fix all is one step in History ("Fix 3 Pinholes"), so Undo
  takes it back. Both are greyed while the list is out of date, and are
  refused, with the reason in the status bar, on a locked or hidden layer.
- Untick a rule to stop checking for it. Which rules are ticked is
  remembered between sessions.

## Color Profile

**Image > Color Profile...** shows which colour profile the image is tagged
with: **Untagged (shown as sRGB)**, **sRGB**, an embedded profile by name
and size (**Display P3 (embedded profile, 536 bytes)**), a PNG gamma value
alone (**Gamma 2.2 only**), or **Unreadable profile**. daubED always shows
and edits the stored numbers as they are; the tag is what other programs
read (see [Colour profiles](07-files-and-formats.md#colour-profiles)).

- **Assign** changes the tag and no colour: **Untagged**, **sRGB**, or
  **Load an .icc File...** for an RGB profile on disk. A file that is not a
  readable RGB profile is refused, with the reason under the buttons.
- **Convert to sRGB** changes the stored colours so they look the way the
  tag says they should, then leaves the image untagged, which every viewer
  reads as sRGB. On an indexed image only the palette entries change, never
  which entry a pixel uses. Squeezing a wide-gamut colour into sRGB can turn
  two different entries into the same colour; the status bar says how many.
  An image opened as truecolour from an indexed file converts the palette
  it saves back into as well, so **Save Back as Indexed** still works.
- Convert is greyed, with the reason shown, when there is nothing to
  convert (untagged or already sRGB) or the tag cannot be converted from: a
  profile that cannot be read, or a PNG gamma or primaries value with no
  ICC profile behind it.
- Each is one step in History, so Undo puts back the old tag, and with
  Convert the old colours too.

## Adjustments and effects

The two menus split on what an operation needs to know. An **adjustment**
works out each pixel's new colour from that pixel alone. An **effect**
looks at a pixel's neighbours, or generates something new.

On an indexed image:

- Most adjustments recolour the **palette** instead of the pixels, so every
  pixel follows and no index changes. A palette adjustment cannot be limited
  to a selection and is greyed while one exists. Threshold, Apply Colormap,
  Apply Translation, Colour to Transparency and Remove Background write
  indices directly, so a selection can limit them.
  See [Indexed Images and Palettes](03-indexed-images-and-palettes.md) for why.
- An effect either works on the indices directly, writing only indices the
  image already uses, or needs colours in between two palette entries and
  so is truecolour only. Those are greyed on an indexed image with the
  reason on the menu item, rather than converting the image behind your
  back. Convert to Truecolour first if you want one anyway.

Most open a dialog with a **Preview** checkbox, which shows the result on
the canvas as you change the values. Nothing is written until you press OK,
and Cancel leaves the image as it was. On a truecolour image an operation
changes the active layer, limited to the selection if there is one. Any of
them can be recorded into a [macro](08-macros.md).

A feathered selection on a truecolour image blends the result with the
original across its soft edge, so even an effect that only moves or copies
existing pixels (the distortions, Panel Shift, Pixelate, Make Seamless,
Smart Fill) can leave new in-between colours there. Where this page says
an effect writes only colours already in the image, that holds with a hard
selection or none. An indexed image cannot carry a feathered edge, so it
is unaffected.

The **?** button beside OK explains each setting in the dialog: what it does,
its range and its default, and why it is greyed if it is. Its **More in Help
Contents** link opens this book at the operation's own description. In most
dialogs, hovering a setting shows the same explanation; in Levels and Hue /
Saturation the **?** button is the place to look.

A dialog with more than one setting also has a **Preset** row at the top,
for settings you use often. It lists the presets saved for that operation,
and choosing one sets its values; the list shows Custom once you change any
of them, and the preset's name again if you change them back. The
**Presets** button beside it saves the dialog's values under a name (Save
Current As), deletes the preset shown, and opens the preset folder. A preset
saves every setting in the dialog, including any the current mode ignores
(Posterize's Luminance levels while Mode is Per channel), so choosing it
brings those back too. A palette-index setting, such as an outline or shadow
colour on an indexed image, is saved as the position in the palette, not as
the colour, so on an image with another palette it takes whatever colour
sits at that position. Presets are `.json` files in a folder per operation,
such as `presets/outline`, under daubED's data folder (the same one the
macros folder is in), or under the folder the `DAUBED_PRESET_PATH`
environment variable names. A file that cannot be read is listed greyed,
starting "(couldn't load)", with the reason on its tooltip. A few dialogs
(so far only Add Noise) also list ready-made presets ending " (factory)".
Those cannot be changed or deleted; Save Current As makes an editable copy.

Each number in these dialogs (except Channel Mixer's grid) has a small reset button after it, which puts
that one value back to its default and leaves every other value as you set
it; **Restore Defaults** resets the whole dialog at once. Either way the
preview follows, and nothing is written until OK. Tab reaches the button,
and Space or Enter presses it without closing the dialog. A greyed number's
reset is greyed with it, so the value it is keeping for later stays kept. In
Levels the button resets that box on the channel showing, and in Hue /
Saturation that slider in the range showing. In Posterize with Linked
ticked, resetting one channel leaves the other two where they were; the next
change you make moves all three together again. The curve and gradient
editors have no such button: Curves' Reset Channel and the stops editor's
Reset to Black and White and Reset Midpoints work as before.

Both menus group their commands into submenus, listed below in the order
they appear. An [addon](10-addons.md) can add a row to one of these
submenus or open a submenu of its own.

Some effects are truecolour only, because each needs something an index
cannot hold: a colour between two palette entries, a partial alpha, or a
colour stored under a transparent pixel. That includes all the blurs, as well
as Sharpen, Bleed Edges, Feather Alpha, Glow, Emboss, Dither, Quantize, Local
Contrast, Vignette, Oil Paint, Pastel and RGB Split, plus Gradient Map
per Frame and Hue Shift per Frame in [Animation](#animation). The rest work on the indices
directly, so they run on an indexed image too. Bevel uses a palette ramp on
indexed layers and keeps every pixel's original alpha.

### Repeat the last effect

At the top of **Effects**, **Repeat Last Effect** (`Ctrl+F`) reapplies the
last adjustment or effect that changed an image, using the same settings,
including its random seed. **Reopen Last Effect...** (`Ctrl+Alt+F`) opens its
dialog with those settings so you can change them first. The rows name the
remembered operation. An operation without a dialog can only be repeated.

Both commands use only the active image, its current pixel selection and
the usual layer or frame rules, even when several images are highlighted.
Finish or cancel any unfinished canvas edit first. Repeat recalculates on
the current pixels as a new undo step; it is not Redo. It remembers the
settings across document switches in the same window, not across restarts.

## The Recolour Wizard

**Adjustments > Colour > Recolour Wizard** lets you recolour parts of an image
and reuse the same adjustments on another. For example, add a **Colour range**,
choose **Pick from Image**, click a red area, then move **Hue** in Quick adjust.
Tick **Show selected region** to outline the colours you have picked out.

![The Recolour Wizard: the region list on the left, the selected colour range's bars, Quick adjust and steps on the right](images/09-whole-image-recolour-wizard.png)

*A Colour range region over the reds: Hue 120 in Quick adjust, then a Posterize step.*

The regions on the left match the **starting image**. If one turns red into
blue, a later blue region still matches only the colours that started blue.
Regions run from top to bottom; where they overlap, both apply. Untick a
region to leave it out. There are four kinds:

- **Whole image** applies everywhere, including transparent pixels. Keep this
  region alone to use the wizard as a single chain of adjustments.
- **Colour range** uses hue, saturation and lightness together. Drag the markers
  to set each range and its falloff. For greys, choose **Any hue** and a low
  saturation band. Fully transparent colours are left alone.
- **Palette indices** selects a run of entries by number. On an indexed sprite
  this can distinguish two entries that look identical; it needs an indexed image.
- **Everything else** takes what the enabled colour and index regions leave,
  including the remaining fraction of a soft edge. It ignores Whole image
  and fully transparent colours. A recipe can have one such region.

**Pick from Image** on a Colour range fits the range to the colour you click
and the colours like it in this image: the group it belongs to, such as its
dark reds, light greys or browns. The range covers that group's hues,
saturations and lightnesses, and each falloff stops halfway to the nearest
colour of another group, so the plain reds beside a sprite's dark reds are
left out. A region you have not renamed takes the group's name ("Dark reds").
When the image holds only the one colour you clicked, the range is a fixed
band round it instead. On a photograph, where one group runs into the next,
each falloff keeps at least 2 so the edge is not a hard line.

**Regions from This Image**, at **Add > From This Image...** under the
region list, lists every colour group the image holds, largest first, with
its swatch and its share of the image. On a truecolour image with a
selection it lists the selected colours only, as Pick from Image fits them. **Detail** lists whole families
(Reds, Browns, Greys) or splits each into dark, plain and light. Select a
row to outline what it would reach on the image; tick a row to see the
hue, saturation and lightness its range would cover, and any other group it
would also reach. Ticking a family unticks its dark and light rows, and the
other way round, so a family and its tiers never become two regions over
the same colours. On an indexed image a
**Palette ramps** group also lists the palette's runs of one colour family
("Reds 16 to 47"), each added as a Palette indices region; a ramp that
darkens from orange into brown counts as one. **Add** makes a region for
every ticked row, fitted the way Pick from Image fits one and named after its
group, above Everything else when the recipe has one; **Also add Everything
else** adds that region too. **Undo Add 3 Regions**, beside Show selected
region, takes the whole add back, and asks first if you have changed
anything since, since those changes go too. Loading a recipe clears it.

For the selected region on the right, **Quick adjust** applies Hue, Saturation
and Lightness first, then Brightness and Contrast. Leave a group at zero to
skip it.

**Aim at a Target...**, under Quick adjust, sets Hue, Saturation and
Lightness for you. It opens the same Aim row as Hue / Saturation's (see
below): set or pick the figures the region should end up with, tick them and
press **Aim**. The region is measured as it starts, after the regions above
it, weighted by how much of each colour it reaches, so a colour at the edge
of a falloff counts for less and moves less. The aim allows for that, so the
region's figures land on the target even when most of it is soft.
Brightness and Contrast are kept as set; the region's own steps below Quick
adjust run afterwards and are not part of the aim. It cannot aim an unticked
region, one that reaches no colour, one that cannot run on this image (it
says why), or one below a region that refused, nor any region of an indexed
image while there is a selection. Close the window and the sliders keep
their new values.

Below Quick adjust, add any further adjustments for that region:

- **Add** appends an adjustment from the Colour or Tone submenu and opens its
  own dialog, starting from the values its menu row would open with. Cancel
  that dialog and the step is not added.
- **Edit** (or a double-click) reopens a step's dialog. It shows the image as
  the steps above it leave it, so its histogram and preview read what the
  step will really change. While it is open the canvas shows the result up to
  that step only; the steps below come back when it closes.
- Untick a step to leave it out without losing its values. **Move Up**, **Move
  Down** and **Remove** rearrange the list, and order matters: Levels then
  Gradient Map is not the same as Gradient Map then Levels.
- Each row lists the values it changes from their defaults (hover it for every
  value it runs with), and says **no change** when a step
  changes nothing, or why it cannot run, which greys OK.
- **Add > Steps from a Macro** appends a saved macro's adjustments to this
  region. **Recipes > Save as Macro** is available for a single Whole image
  region with steps to run.

On truecolour images, each step blends into the active layer through the
region and any existing selection. On indexed images, a colour region runs
its steps over the palette, then blends the result **once per entry**. So a
soft edge can look different after several steps. Levels, Auto Level, Auto
Level and Midtones and Auto Contrast also read the whole palette on indexed images rather than just the region. Deselect
before applying a colour region to an indexed image. The indices do not move.

**Recipes > Save Current As** keeps the regions and their adjustments for
another session. Choose a saved recipe in the dialog to edit it, or use
**Adjustments > Colour > Apply Recolour Recipe** to run it without opening
the wizard. With several images selected in the strip, you can run it on all
of them. Each image matches its own colours and gets one undo entry if changed;
a refusal in a region recipe leaves that image untouched. Cancel discards
dialog edits; reopening starts with the last accepted settings in this window.

A single enabled Whole image region records and transfers its steps as before.
Other region recipes, and Apply Recolour Recipe, record as one Recolour
Recipe step that holds a copy of the recipe (see Macros). Transfer Steps
cannot split a region recipe into steps.

Recolour Entries, Remap Palette and Load Palette are not adjustments and are
not offered here.

## Recolour goals

**Recolour Goal**, at **Goal...** under the region list, works the other way
round: describe the result and the wizard sets up the adjustments. **Make**
names the colours: the selected region, or a colour group this image holds
(**From This Image...**, the same list as Regions from This Image, choosing
one), which OK adds as a new region above Everything else. **Change** says
what happens to them:

- **change colour to** a colour in **To**: a word ("blue", "dark blue",
  "light grey"), one you choose with the swatch, or one you **Pick from
  Image**. **Keep light and dark** keeps the colours as dark or light as
  they are, so dark reds become dark blues; untick it and they take the new
  colour's lightness. **Keep vividness** does the same for how vivid they
  are. A word for a family keeps both, a word with dark or light keeps
  vividness only, and a chosen or picked colour keeps neither. Changing to
  a grey, black or white aims both at the grey, so neither tick applies.
  Changing greys to a colour adds a Colorize step, since a grey has no hue
  to turn.
- **darker**, **lighter**, **midtones darker** and **midtones lighter**
  (a Hue / Saturation step that leaves black and white where they are),
  **more vivid**, **muted** and **grey**, **warmer** and **cooler** (toward
  orange or blue, the short way round), **shade**, **tint** and **tone**
  (a Tint step toward black, white or grey), **tint with** a colour, and
  **more contrast** or **less contrast**. **Strength** says how far:
  slightly, moderately or strongly.

The dialog shows the colours' average hue, saturation and lightness now and
after, says exactly what OK sets up, and with **Preview** shows the whole
recipe's result on the canvas. The amounts are worked out the way Aim at a
Target works them out, soft edges included, and stored as plain amounts, so
every image the recipe later runs on gets the same shift. A Colour range or
Palette indices region you have not renamed is named by what its colours
become ("Dark reds to dark blue"); Whole image and Everything else keep their
names, since they reach far more than one group of colours.

The region's row then reads **Goal:** and the goal. **Goal...** on it reopens
the goal filled in, and OK replaces the goal rather than adding a second one
on top: Quick adjust goes back to where it was before the goal, the goal's
own step is taken out wherever you moved it and the new one goes first, and
your own steps stay. If you
have changed its sliders or its step by hand since, the row says **(edited
since)** and the dialog warns that OK puts the goal's values back. **Undo
Goal**, beside Show selected region, takes the goal back as it was set up.
The goal is remembered with the wizard's recipe until the window closes; a
saved recipe keeps the regions and amounts it set up, not the goal itself.

## Color Lookup

**Adjustments > Color Lookup** applies a `.cube` lookup table, the format
colour-grading programs and other editors export a "look" in. Choose a file
with **Browse** or from **Recent**, set **Strength** (100% is the table's full
result, lower values move each colour only part of the way), and preview it
on the canvas before pressing OK.

- **On an indexed image it recolours the palette.** Every layer and frame
  changes, but no pixel index moves: duplicate colours stay separate entries,
  transparency and the palette's length are untouched, and the image saves
  at the same depth. A selection cannot narrow a palette edit, so deselect
  first.
- It always works on the active image, even with several selected in the
  strip.
- **On a truecolour image it changes the active layer only**, inside the
  selection if there is one (a feathered selection blends in). Alpha is never
  changed. A locked or hidden layer refuses it.
- **Supported files:** a single 1D table (each channel through its own curve,
  up to 65536 entries) or a single 3D table (up to 65 x 65 x 65), in a file of
  at most 32 MiB, with an optional title and input
  range (`DOMAIN_MIN`/`DOMAIN_MAX`, or the `LUT_1D_INPUT_RANGE`/
  `LUT_3D_INPUT_RANGE` pair). A file holding a 1D shaper and a 3D table
  together is refused, as is anything malformed; the dialog says why. 3D
  tables are interpolated trilinearly.
- **The table is read once, when you choose it.** Changing the file on disk
  while the dialog is open does not change what is applied; choose it again
  to reread it. Recent keeps the last eight tables applied in this window,
  until daubED closes. The dialog reopens holding the table and Strength
  last applied, without reading the file again, even after an undo;
  **Restore Defaults** clears it.
- **Colour space:** the table is applied straight to the stored 8-bit colours.
  A table made for log footage or a linear-light pipeline expects input this
  image does not have, and will look wrong.

Color Lookup is greyed while a macro is recording, and Repeat Last Effect does
not repeat it, since a replay would depend on a file staying the same.

## Style Transfer

**Effects > Stylize > Style Transfer** rebuilds the active layer out of small
square patches copied from another image, the style. Each patch is chosen to match
the light and dark of what it replaces, so the layer keeps its shapes and
takes on the style's texture: a brick wall in the grain of a rock, a sprite
filled with a material. It copies texture and nothing else. It is not a
painterly filter, and it knows nothing about brush strokes or subjects.

Pick the **Source** first: another open image, read as it looks, or another
layer of this image, read as it is stored. The row is greyed until there is
one or the other.

- **Patch size** is the width of the copied squares. Smaller follows the
  layer's shapes more closely; larger keeps more of the style's texture.
- **Structure** sets how strongly patches follow the layer's light and dark.
  Lower lets neighbouring patches agree with each other instead, which reads
  more like the style and less like the layer.
- **Passes** rebuilds the layer again with patches two thirds the size, which
  follows finer detail and takes longer.
- **Colours**: Style copies the style's colours. Original keeps the layer's
  own colours and takes only the style's light and dark.
- **Strength** blends the result with the original.
- **Seed** picks which random sample of a large style is searched. On a
  small style every patch is tried and the seed changes nothing.

Only visible pixels are rebuilt, inside the selection if there is one (a
feathered selection blends in on a truecolour image). Fully transparent
pixels are never written, and a truecolour pixel keeps its own alpha.
Transparent parts of the style are never copied. A locked or hidden layer
refuses it.

**On an indexed image only palette indices are copied**, so the source must
use exactly the same palette: another layer of the image, or another open
image on the same palette. Any other source is refused in the dialog; use
**Image > Convert to Truecolour** first if you want it anyway. Colours and
Strength are unavailable there, since either would need colours the palette
does not have. A palette entry that is partly transparent is copied like any
other, so a pixel given that entry takes its transparency with it.

It works best with a style up to a few hundred pixels across, and the time
it takes grows with the area being rebuilt: a sprite or a 128 x 128 texture
takes seconds, a large image takes minutes. The line under the options says
how many patches that is. The progress window has a Cancel button, and on a
large image Preview starts unticked. A preview that has finished is what OK
applies, without working it out again. The result does not tile even when
the layer did; **Effects > Texture > Make Seamless** repairs the edges.

Style Transfer is greyed while a macro is recording, and Repeat Last Effect
does not repeat it, since a replay would depend on another image staying the
same. The dialog reopens with its last settings until daubED closes, but
never with a source chosen.

## Displace by Map

**Effects > Distort > Displace by Map** shifts each pixel by an amount read
from a second picture, the map. It heads the Distort submenu, above the
effects that need no second picture.

Pick the **Map** first: another open image, read as it looks, or another
layer of this image, read as it is stored. The row is greyed until there is
one or the other.

- **Horizontal** and **Vertical** are how far the map moves the picture, in
  pixels. A white map pixel moves it right and down and a black one the
  other way; mid grey (128) or a transparent map pixel leaves it where it
  is. Black moves it the full amount and white a touch less, since 128 sits
  just above the middle of the range. On a truecolour map a partly
  transparent pixel moves it part of the way (an indexed map's pixels count
  in full or not at all), and a negative amount swaps the directions.
- **Map reads** is Brightness, one value for both directions, or Red and
  green, where red drives the horizontal move and green the vertical one.
- **Map size** is Stretch to fit, which scales the map over the whole canvas,
  or Tile, which repeats it at its own size from the top-left corner. The map
  stays lined up with the canvas, not with the selection.
- **Edge** and **Sampling** work as in the Distort effects below.

For heat haze or rippled glass, fill a spare layer with
**Effects > Render > Clouds**, choose it as the map and try 4 to 8 px. For a
flowing liquid flat, keep a tiling Clouds map in another image, set Edge to
Wrap and Map size to Tile, and between frames roll the map with
**Image > Offset** before running the effect on the next frame: the dialog
reopens on the same map and settings and reads the map as it is now.

An indexed image keeps its exact palette indices, and the map may use any
palette. A selection limits where pixels are written, not where they are
read from. Unlike Jitter / Displacement, which makes its own random pattern
from a seed, this moves pixels where you painted the map. It has no presets,
is greyed while a macro is recording, and Repeat Last Effect does not repeat
it, since a replay would depend on another image staying the same.

## Synthesise Texture

**Effects > Texture > Synthesise Texture** grows a new texture of the size you choose
from a sample of the active layer: a 64 x 64 flat from a 32 pixel swatch, a
wider version of a wall, or a tileable version of a crop that does not tile.
It copies overlapping square patches of the sample and joins each to its
neighbours along the line where they agree best, so the result looks like
the sample without simply repeating it. The result opens as a new image; the
one you sampled is not changed.

The sample is the active layer's visible pixels, inside the selection if
there is one, at most 256 x 256. Select the part of a texture you want more
of. A locked or hidden layer can be sampled; a layer group cannot.

- **Width** and **Height** are the new image's size.
- **Patch size** is the width of the copied squares. Larger keeps bigger
  features whole.
- **Variation** lets each pick stray from the best-matching patch. At 0 the
  best match always wins, which can repeat stretches of the sample; higher
  mixes it up more, at some cost to how well patches join.
- **Seed** picks among those near-best patches. It changes nothing at
  Variation 0.
- **Tile on** makes the right edge continue into the left (Horizontal), the
  bottom into the top (Vertical), or both, so the new image repeats without
  a visible seam. A size too small for the patch to tile is refused with the
  reason under the options.

**Show tiled** draws the preview two by two, so you can see whether the
edges join before pressing OK. The line under the options says roughly how
long it will take; a large sample at a small patch size takes longest, and
Preview starts unticked when it would take more than a couple of seconds. A
preview that has finished is what OK opens, without working it out again.

**Regular patterns such as bricks or tiles can come out misaligned**: rows
of bricks break up, mortar lines step. Raise Patch size until one patch
spans a whole course and the rows hold.

On an indexed image only palette indices are copied, so the new image uses
the same palette and no new colours. Synthesise Texture is greyed while a
macro is recording, and the dialog reopens with its last settings until
daubED closes.

## Alpha

![The Alpha adjustments, each applied to one partly transparent test image](images/09-whole-image-alpha.png)

*Each Alpha adjustment applied to the same image, its top band fading in and its blue blocks half clear.*

- **Luma / Alpha** has two modes for truecolour layers. **Luma to Alpha**
  multiplies existing alpha by brightness: black goes clear, white keeps its
  alpha, and greys become partly transparent. It leaves hidden RGB alone.
  Without **Lift RGB off black**, the layer darkens when placed over black.
  Turn Lift on for smoke or sparks rendered over black: it brightens the
  remaining RGB (neutral grey becomes white), but saturated colours can clip.
  **Alpha to Grey** turns opacity into visible grey: even pixels with zero
  alpha become opaque black. Duplicate the layer first if you need the original.
  For a mask from a different layer, use [Alpha from Layer](06-layers-and-history.md#alpha-from-layer).

- **Set All Alpha to Max** makes every partly transparent pixel fully
  opaque, and never makes anything more transparent. Its option to include
  fully transparent pixels reveals whatever colour is stored under them; it
  is off on an indexed image, where it would fill in every sprite's
  see-through background.
- **Alpha Threshold** snaps every alpha value to fully opaque (at or above
  the threshold, 128 unless you change it) or fully transparent. Soft-edged
  art from another editor cannot be converted to indexed until it has no
  partial alpha left, and this is the step that gets it there.
- **Colour to Transparency** makes every pixel of one key colour fully
  transparent, the "magic pink" background much older game art carries
  instead of real transparency. Nothing is ever made partly transparent,
  and the colour stored under a keyed pixel is kept. **Tolerance** (0 %
  unless you change it) also takes in pixels whose red, green and blue are
  each that close to the key, which clears the speckle a JPEG leaves; it
  is off on an indexed image, where the key is one exact palette index. On
  an indexed image whose palette already has a transparent entry, the key
  pixels on the active layer become that entry, so the image still has only
  one transparent index. With no transparent entry, the key entry itself
  turns transparent on every layer, so a selection cannot limit it, and the
  command is greyed while one exists. For soft transparency instead of a
  hard cut-out, use Colour to Alpha.
- **Colour to Alpha** turns one background colour into transparency and
  keeps what was drawn over it, partly transparent where it was blended
  in: a glow, smoke, fire or an antialiased edge rendered over a flat
  colour becomes a soft layer you can put over any background. Each pixel
  gets the least opacity that still reproduces it over the **Key colour**
  (black unless you change it), and its colour is adjusted to match, so
  placed back over the key the layer looks exactly as it did. Pixels that
  were already partly transparent keep that, multiplied in, and fully
  transparent pixels are left alone. **Transparent at or below** (0 %)
  clears pixels that close to the key, for a cleaner edge at the cost of
  the exact match over the key. **Opaque at or above** (100 %) leaves
  pixels that far from the key as they were; lowering it makes more of
  the layer solid and still matches exactly over the key.
  Truecolour only. Use Colour to Transparency for a hard key or on an
  indexed image, and Luma to Alpha to make brightness itself the opacity.

Set All Alpha to Max, Alpha Threshold and Colour to Transparency touch alpha
and nothing else; Luma / Alpha and Colour to Alpha also rewrite colour.
Elsewhere only Curves' Alpha mode, Gradient Map's Alpha output and an
indexed Threshold onto a transparent entry change alpha. On an indexed
image those first three change which palette entries are transparent,
except when Colour to Transparency moves key pixels onto an existing
transparent entry.

### Remove Background

**Remove Background** finds the background from the colours along the edge
of the image and erases it. It suits backgrounds whose colours differ from
the subject's edge: a flat or drifting key colour on a sprite rip, a sky or
studio backdrop, a gradient, a checkerboard, light noise. It does not
recognise objects, so a cluttered photo whose background shares colours with
the subject is out of its reach.

It collects every colour on the chosen edges, then takes each pixel within
Tolerance of one of them that the edge can reach without crossing another
colour. A background colour inside the subject is therefore left alone
unless you ask for it.

- **Output**: **Erase background** makes the background transparent.
  **Select background** and **Select subject** set the selection instead and
  change no pixels, so you can check the result, adjust it with the
  selection tools, or run another command on one part only. The preview
  always shows the erase: what it erases is the background, and what remains
  is the subject.
- **Tolerance** (8 % unless you change it) is how far each of red, green and
  blue may be from a collected colour and still count as background. Raise it
  for a background that drifts or is noisy. The edge has to reach a pixel for
  it to go, so a generous value rarely reaches into the subject.
- **Edges** chooses which sides the colours are collected from: All edges,
  Top and sides, Top only, or Left and right. Leave out a side the subject
  touches, such as the bottom of a standing figure.
- **Enclosed areas**: **Keep** leaves background-coloured areas the edge
  cannot reach, such as the gap between an arm and a body. **Remove** takes
  those too when they are at least **Minimum area** pixels (16 unless you
  change it), so the subject's own small specks of the colour stay.

The edge is always hard: each pixel is kept or erased whole, and on a
truecolour image the colour stored under an erased pixel is kept, as Colour
to Transparency keeps it. On an antialiased or soft subject a thin fringe of
the background colour can stay along the edge. Where the background is one
flat colour, **Colour to Alpha** keyed to it fades that fringe after the
erase. Run it on a selection along the edge, since it makes every pixel
partly transparent by how much of the key it holds.

**A selection narrows it.** Only pixels inside the selection are looked at
or changed. A rectangular selection has its colours collected along its own
edges; any other shape along its whole outline, and Edges is greyed. So for a
hard case, draw a loose lasso around the subject: its outline becomes the
edge the background colours are taken from. A feathered selection fades the
erase out where the selection does, and the Select outputs keep its feather.

On an indexed image the background takes the palette's transparent entry,
and the palette is not changed. At 0 % Tolerance it matches the collected
palette indices exactly, so a duplicate colour under another index stays;
above 0 % it compares the palette colours. If the palette has no transparent
entry, a fully transparent one is added at the end, in the same undo step as
the erase. That can raise the bit depth the image saves at: a 16-colour image
saved at 4 bits gets a 17th entry and saves at 8. A full 256-entry palette
has no room for one, so Erase background is refused there and nothing is
previewed; make an entry transparent with Colour to Transparency first, or
use a Select output.

Select background and Select subject also run on a locked or hidden layer,
since they only read it, and with several layers selected they run once, on
the active layer. If either would select nothing (no visible pixel on the
collected edge, or no subject left), nothing changes and the status bar says
why; a macro stops at that step rather than run the steps after it on the
whole layer.

## Colour

![The Colour adjustments, each applied to one dull test image](images/09-whole-image-colour.png)

*Each Colour adjustment but Match Colours applied to the same dull, warm test image.*

- **Channel Mixer** builds each RGB output from signed percentages of the
  original red, green and blue plus a constant. Identity leaves RGB alone;
  **Monochrome** uses one editable grey row. **Preserve luminosity** in colour
  Mix scales the result back to its original brightness; a colour too
  bright to fit pales towards grey rather than changing hue. **Swap**,
  **Copy**, **Extract** and **Invert** work directly on channels. Extract
  writes the chosen channel as grey in place, not on a new layer. All modes leave alpha alone. On indexed
  images, remove any pixel selection first: the Mixer edits the palette for
  every layer, even hidden or locked ones, without changing a single index.
  To edit transparency instead, see [Luma / Alpha](#alpha) or use
  [Alpha from Layer](06-layers-and-history.md#alpha-from-layer).

  ![The Channel Mixer in Mix mode, red and blue outputs mixed from other channels](images/09-whole-image-channel-mixer.png)

  *Mix mode: each output row is built from the input columns.*

- **Match Colours** recolours the image toward another image's colours.
  Pick the **Source**, another open image or another layer of this one, and
  it measures that source's visible colours: their average and how widely
  they spread on each channel and together. The image is then moved so its
  own average and spread match. **Strength** blends toward the original, and
  **Keep brightness** keeps each colour's brightness and takes only hue and
  saturation from the match. Fully transparent pixels count for nothing, and
  a selection narrows both what is measured and what changes. On an indexed
  image it recolours the palette for every layer at once, measured over every
  layer's pixels, so remove any pixel selection first. A preset or macro step
  stores the measurements, not the source image: it applies with no source
  open, and on each image it matches that image's own colours to them.
  **Restore Defaults** drops the measurements and puts Strength and Keep
  brightness back.

- **Vibrance** boosts saturation proportionally more in muted colours than
  in strongly saturated ones. It keeps hue and lightness, and leaves greys
  alone. Use negative **Amount** to reduce saturation; -100% gives greyscale.
- **White Balance** corrects a colour cast. Positive **Temperature** warms
  the colours, and positive **Tint** pushes toward magenta rather than green.
  These are relative corrections, not Kelvin. Where **Pick Neutral from
  Image** is available (X11), click a midtone that should be grey. The picker
  reads the original active layer, even while Preview is on. Avoid very dark,
  clipped or transparent samples. Both values remain editable and presets
  and macros store the values, not the point you clicked.

- **Color Balance** pushes one range of tones (or, with Method set to
  Simple, every tone) towards red, green or blue, or away from them
  towards cyan, magenta or yellow. Choose the range
  (Shadows, Midtones or Highlights) and move its three sliders; each run
  changes one range, so balancing the shadows and the highlights
  differently takes two runs. Preserve luminosity, on by default, keeps
  every colour as light as it was, so only its tint changes. **Method**
  chooses how the sliders work: Tonal ranges (the default) is what this
  entry has described so far, and Simple shifts every tone by the same
  amount, matching BoltBait's Color Balance script for Paint.NET (the
  CodeLab source from the Paint.NET forum). Under Simple, Range and Preserve
  luminosity have no effect.

  ![The Color Balance dialog with the shadows pushed towards cyan and blue](images/09-whole-image-color-balance.png)

  *Shadows cooled: towards cyan and blue, one range per run.*

- **Gradient Map** replaces every colour with the colour at its brightness
  on a ramp: the darkest colours take the ramp's left end, the lightest its
  right. **Map by** picks what decides a colour's place on the ramp:
  Luminosity (the default), one of Red, Green, Blue or Alpha, one of Cyan,
  Magenta, Yellow or Key (black), or Hue, Saturation or Value. **Ramp
  from** chooses where the ramp comes from. **Gradient stops** is a bar you
  edit: click it to add a stop, drag a stop's marker to move it, and
  right-click a marker or press Delete to remove it (a ramp keeps at least
  two, and holds up to 256). The colour button under the bar sets the
  selected stop's colour, and **Opacity** how transparent it is.
  **Position** places the selected stop exactly, never past its
  neighbours. Two stops dragged onto the same spot make a hard step rather
  than a blend. A small diamond between two stops is that pair's
  **midpoint**, where their colours mix half and half: drag it towards
  either stop to move the blend that way, or right-click it to put it back
  in the middle. Grabbing a diamond selects the stop on its left, so
  **Midpoint** shows its percentage and can set it exactly; it greys on
  the last stop and on a hard step, which have no gap to blend across.
  Adding a stop between two others puts both new midpoints in the middle.
  A diamond is hidden on a pair too close together on the bar to grab, but
  its midpoint still applies.

  The **Stops** menu has Spread Evenly, which spaces the stops at equal
  distances, Reset to Black and White, and Reset Midpoints. Above them,
  **Stops from Palette Entries** copies the palette range set on the
  Palette range tab into the bar as stops, one per entry (fully transparent
  entries skipped), so a palette's own shade ramp becomes stops you can
  edit. Set the range on the Palette range tab, then take the menu item: it
  names the entries it will copy. On a truecolour image it reads **Stops from
  Palette Range** and is greyed. **Pick Colour from Image**, at the bottom, turns
  the pointer into a cross: click the canvas to give the selected stop the
  colour there, as the active layer holds it rather than as the preview
  shows it (a tile copy picks the pixel it shows, as the Picker
  does). Esc, a right-click or a click anywhere but the image cancels. It
  is offered on X11 only, since other window systems do not deliver that
  click to the dialog.

  A strip above the bar shows where the image lands on the gradient: how
  much of it takes each part of the ramp, after Black and White point,
  Offset, Wrap, Repeat, Mirror and Reverse. Fully transparent pixels are not counted. On
  a very large image it reads a random sample of the pixels, so a rare
  colour may not show. It follows every change to those, so you can see
  which stops actually matter.

  Tab moves to the bar like any other control, and while it has focus
  (shown by a highlighted outline) it takes these keys:
  - **1** to **9** and **0** select the first to tenth stop, and **+** (or
    **=**) and **-** the next and previous one.
  - **Left** and **Right** move the selected stop one step, **Ctrl+Left**
    and **Ctrl+Right** ten, never past its neighbours.
  - **Up** and **Down** change its opacity by 4, by 16 with Ctrl.
  - **Enter** opens its colour, **Delete** removes it, and the **Menu** key
    opens the Stops menu.

  **Undo** and **Redo** beside the colour button take back edits to the
  stops alone, without touching the image; while the dialog is open your
  usual Undo and Redo keys do the same. Each key press on the bar is one
  step.

  **Palette range** takes the ramp from palette entries First entry to Last
  entry instead, on an indexed image only, skipping fully transparent ones,
  so the image is recoloured onto a shade ramp the palette already holds.
  First entry and Last entry are on the Palette range tab.

## Gradient Map options

The rest of Gradient Map's controls sit on four tabs. A tab whose title ends in
`*` holds a setting changed from its default, so a preset or a value
remembered from last time cannot hide on a tab you have not opened.

![The Gradient Map dialog: a four-stop ramp in the stops bar, the stop editors under it, and the Blend tab open](images/09-whole-image-gradient-map.png)

*A four-stop ramp from deep indigo to pale yellow, the strip above it showing where the image lands.*

- **Blend.** **Blending** chooses how colours mix between stops: sRGB,
  the default; Linear light, which gives brighter midpoints and is how
  Paint.NET's Gradient Mapping plugin blends; OKLab, whose steps look
  evenly spaced to the eye; or Hue, short way and Hue, long way, which
  sweep round the colour wheel, so two stops can make a rainbow. A grey,
  black or white stop has no hue of its own and takes its neighbour's,
  so black to red stays red all the way. Saturation still blends, so
  halfway along it is a greyer red than sRGB gives. The long way
  between two stops of one hue, or from a grey to a colour, is a full
  turn of the wheel. **Smooth** curves through the stops instead of
  running straight from one to the next, without ever overshooting a
  stop's colour; it has no effect under the hue blends or while any stop is
  partly transparent, nor between just two stops with a centred midpoint,
  which is already straight. **Steps** cuts the ramp into **Step count** flat
  bands, as Posterize does, or into bands dithered into each other in a
  fine regular pattern (Dithered bands, truecolour only). Step count
  is used only with Steps on. Reverse runs either ramp the other way.
- **Position.** **Black point** and **White point** pick the part of the
  Map by range the ramp spans: everything at or below the black point
  takes the ramp's start, everything at or above the white point its
  end. A White point at or below the Black point counts as one
  step above it. **Offset** slides every colour's place along the ramp, and
  **Wrap** decides what happens past an end: on, the colour continues
  from the other end; off, it holds at the end. Wrap has no effect at Offset
  0. **Repeat** runs the ramp several times across the range, for
  stripes, and **Mirror** runs every other copy backwards so the copies
  meet without a seam; Mirror needs Repeat 2 or more.
- **Output.** **Alpha** keeps each pixel's own transparency (the
  default), takes the gradient's alpha at that place, or multiplies the
  two, so a sprite's transparent background stays transparent while a
  partly transparent stop fades the rest. Taking or multiplying the
  gradient's alpha works on a truecolour image only, and Map by Alpha is
  truecolour-only too. **Mix** blends the result with the original
  image; at 0% the operation changes nothing.
- **Palette range.** **First entry** and **Last entry** pick the palette
  entries Ramp from: Palette range uses, and that Stops from Palette
  Entries copies. They stay editable under Gradient stops and grey on a
  truecolour image.

A partly transparent stop still shapes the blend on both kinds of image,
since it tints its neighbours less, so the bar shows the colours that
are applied. The bar draws Blending, Smooth and Steps but not Reverse,
and dithered bands draw flat there. A checkerboard shows through the bar only while Alpha takes
or multiplies by the gradient's. On an indexed image this recolours the
palette and leaves every pixel's index alone.

**Preset**, at the top of the dialog, works as described under
[Adjustments and effects](#adjustments-and-effects), and each
preset there shows a small picture of its gradient as the bar would draw
it (a preset that holds no stops, or that takes its ramp from a palette
range, has none). Its folder is `presets/gradient_map`. Here, and in
Gradient Map per Frame, the **Presets** button can also import gradients
from other programs: **Import Presets** reads Paint.NET
Gradient Mapping's `.xml` files, GIMP and Krita `.ggr` gradients and the
gradients in an `.svg` file, several files at once, and asks before
replacing a preset of the same name. A `.xml` preset is named after its
file and blends in Linear light, as the plugin does. A `.ggr` takes the
name inside it. An `.svg` gives one preset per distinct gradient, named
after the file and, when it holds several, the gradient's id (or its number
in the file, when it has none); only a file's first 256 gradients are read. A straight GIMP segment comes across exactly.
Curved ones, hue walks, a middle very close to a segment's end and a blend
between two opacities, in `.ggr` and `.svg` alike, are held within one level
of the original, in as many stops as that takes; a gradient needing more
than 256 stops is refused. A gradient taking GIMP's foreground or
background colour cannot be imported, and neither can an SVG gradient
coloured `currentColor` or `inherit`, though the file's other gradients
still are. An SVG gradient marked `color-interpolation: linearRGB` blends
in Linear light, any other in sRGB. A
preset saved by an older version of
the plugin carries only its gradient, so importing it leaves Map by,
Offset, Wrap and Alpha as they are. No Paint.NET preset holds the
controls the plugin lacks (Steps, the black and white point, Repeat,
Mirror, Mix), so importing one leaves those as they are too, though every
import turns Smooth and Reverse off, and
so does a preset saved before they existed; the tab markers show any
left changed. Imported presets come close to how
they looked in Paint.NET but not exactly, most visibly on steep ramps:
Paint.NET measures brightness rounding down where daubED rounds to the
nearest level.

## Colour, continued

- **Shift to Target** moves the image's hue, saturation or lightness until
  a measure of it lands on the value you set. Saturation here is how far a
  colour is from grey, 0 for grey, and greys have no say in the hue.

  ![The Shift to Target dialog matching hue 200 and lightness 60, its controls numbered 1 to 7](images/09-whole-image-shift-to-target.png)

  *Shifting a dull, warm image to a blue hue and a little lighter.*

  1. **Measure**: the **Average**, or the **Median** (the middle value,
     which a few outlying colours cannot pull).
  2. **Match hue**, **Match saturation** and **Match lightness**, each with
     its target; editing a target ticks its box.
  3. **Lightness by** chooses whether lightness blends toward white or
     black or curves the midtones, leaving black and white where they are.
  4. **Method** is Hue / Saturation's: Shift to Target finds the
     Hue / Saturation amounts that land the target and applies them that way.
  5. The readout shows what the image measures now and what it will
     measure after, with a note when a target cannot be reached.
  6. **Use Current** fills the targets with what the image measures now, a
     starting point to drag from.
  7. **Pick Target from Image** fills them from a pixel.

  A selection narrows both what is measured and what changes; under a
  soft-edged selection the partly selected pixels move only part way, so
  the result lands a little short of the After
  figure. On an indexed image it measures and recolours the whole palette
  for every layer at once, so remove any pixel selection first; as a step
  of the Recolour Wizard on an indexed image it also aims the whole palette,
  and the step's region then takes its share, so the region will not land
  on the target. A preset or macro step keeps the target, not the amounts,
  so it measures each image afresh and lands each one on the target.

- **Metallize** gives the image a chrome, steel, gold, bronze, copper or
  plastic look by pushing its tones through a Levels curve and mapping them
  onto that material's ramp, deep shadow to pale highlight. **Material**
  sets the Gradient below to a preset; editing the stops yourself switches
  Material to Custom. The Gradient is the same bar as Gradient Map's, with
  its Position box, Stops menu (Pick Colour from Image included) and keys,
  but its stops stay opaque, so it has no Opacity box or Up and Down
  keys, and no midpoints.
  **Black point**, **White point** and **Midtones**
  work as in Levels: with Bands at 0, tones at or below the black point
  take the ramp's darkest colour, tones at or above the white point its
  brightest, and Midtones above 1 brightens what lies between (as Levels'
  Gamma does when Preferences number it the Photoshop way). A white
  point at or below the black point squeezes the range to a single step
  at the black point. **Bands**, off at 0, folds
  the tones into that many light and dark bands for a polished chrome look,
  and **Band shift** slides them (at Bands 0 it has no effect). **Mix** blends
  the result with the original colours. It works from each colour's brightness
  alone: no light direction or surface shape is modelled, so the look follows the image's
  existing shading. On an indexed image it recolours the whole palette, so
  to metallize only part of a sprite (the gun, not the hand holding it),
  use Convert to Truecolour and select that part first. To keep a look you
  like, save it from the **Preset** row.

## Colour, continued

- **Hue / Saturation** (`Ctrl+Shift+U`) rotates every colour's hue and
  shifts its saturation and lightness, keeping the differences between
  colours. It can change the whole image or only one range of colours, and
  can set its sliders for you from a target you give it.
  - **Sliders.** **Hue** turns every colour round the colour wheel.
    **Saturation** takes colours toward grey below 0 and makes them more
    vivid above it; greys stay grey under any Saturation. **Lightness**
    blends toward black below 0 and toward white above it. **Midtones**
    brightens above 0 and darkens below 0 without moving black or white.
    It applies gamma to HSL lightness before the Lightness blend under
    either method: +50 is 0.5, +100 is 0.25, -50 is 2 and -100 is 4.
  - **Method**, below Preset, chooses how Saturation and Lightness are
    measured, for the whole edit. Hue turns the same way under both.
    - **Perceptual**, the default, scales colour around each pixel's
      perceived brightness, so Saturation -100 gives the grey of the same
      brightness and +100 four times the colour, and Lightness blends all
      the way to white at +100 or black at -100.
    - **HSL** scales HSL saturation, so +100 doubles it, and takes
      Lightness only half way to white or black at the ends.

    Coming from another editor: Perceptual matches Paint.NET's
    Hue / Saturation, whose Saturation 100 is 0 here, so its 150 is +50
    here. HSL matches GIMP's Hue-Saturation, with the same numbers.
  - **Range**, below Method, chooses what the four sliders change:
    **All**, the whole image, or one of six hue ranges (Reds, Yellows,
    Greens, Cyans, Blues and Magentas), which changes only the colours of
    that hue. Greys, which have no real hue, are left alone by the ranges.
    - **The hue bar** shows the range chosen, centred on it so even Reds
      draws in one piece: a solid core, changed in full, with a falloff
      either side where the change fades out. The core's start is drawn as
      a `[` bracket and its end as a `]`, and hovering over any part shows
      its value.
    - **Dragging**: drag a core edge, or the core's middle to move the
      whole range, and drag a falloff's marker on the strip below it to
      soften or harden that edge; the strip underneath shows the result.
      Dragging one edge past the other swaps them, so a range round red
      can be set from either side. A range's bounds are set by dragging its
      markers, not by picking a colour from the image (Pick from Image
      below picks a target, not a range).
    - **Saturation and Lightness bars** limit the range further, by
      **Saturation** (how vivid: grey is 0, the purest colour 100) and
      **Lightness** (black 0, white 100), each set the same way with its
      own falloffs, so a range can change only the dark reds or only the
      pale blues; full width is no limit. A line below the bars states the
      whole range in words.
    - Every range keeps its own values, a range with a slider off zero is
      marked `*` in Range, and all of them apply together in one run.
  - **Preset**, above Range, works as in the other dialogs, and a preset
    saved here holds Method, All and every one of the six ranges,
    whichever is showing.
  - **Aim at a target**, below the range, sets the sliders for you:
    1. Open **Aim at a target**.
    2. Choose **Measure**: **Average**, or **Median** (the middle value,
       which a few outlying colours cannot pull). Beside it the row names
       what it measures, such as "the Reds in the active layer".
    3. Set a target: drag the **Hue**, **Saturation** or **Lightness**
       slider or type its value, which ticks its box. The targets start at
       what the region measures and follow it until you take them over, so
       each slider starts where the region is. The bars show the colour
       each value names. Or fill all three with **Use Current** or **Pick
       from Image**, then untick any you don't want to aim. The figures are
       the same as Shift to Target's.
    4. Press **Aim**, or Return in a target: the sliders of the range
       showing move to land the ticked figures there, all at once.
       Lightness is aimed with the Lightness slider; Midtones stays as you
       set it.
    5. Read the lines below: the first shows what the region measures now,
       the second what to do next, and after an Aim what it reached, with
       "(asked N)" where it landed off the value asked. A note says when a
       target is out of reach, and when a figure you did not tick moved too
       (tick it and set it to hold it). More notes than fit are in the
       tooltip. You can still adjust the sliders before OK.

    **The region** on All is the whole edit's (the selection, or on an
    indexed image the palette weighted by how many pixels use each entry);
    on a range it is the colours that range reaches, its bands included, so
    on an indexed sprite you can bring just its reds to a hue, which Shift
    to Target cannot do. What is measured includes the rest of the edit, so
    aiming Reds after an All edit lands Reds where the result will show
    them.

    **Limits:**
    - The sliders are what is kept, so a preset, macro step or Repeat
      replays the amounts and does not re-aim on the next image; Shift to
      Target is the one that aims each image afresh.
    - Over several selected layers it measures the active layer and gives
      the others the same amounts.
    - As a Recolour Wizard step on an indexed image it measures the whole
      palette (a range showing still narrows it), and Pick from Image is
      not offered there.
    - In the macro editor it measures the open image.
    - Effect Brush Settings has no Aim row, since the brush paints only
      under its dabs.

  ![The Hue / Saturation dialog on the Reds range, with the Midtones slider, centred hue bar, result strip, range bands and the Aim row open](images/09-whole-image-hue-saturation.png)

  *Hue / Saturation with the Reds range limited to dark colours: its core
  and falloff on the centred hue bar, the result on the strip below, the
  saturation and lightness bands and the range in words, then the Aim row
  with a hue target ticked.*
- **Invert Colours** turns every colour into its opposite.
- **Apply Colormap** bakes one light level into an indexed image with a
  256-colour palette: the row Palette Preview's Light shows, computed from
  the palette and a fade colour or taken from a loaded COLORMAP, written
  into the indices of the active layer (or the selected layers), inside a
  selection if there is one. No pixel changes its transparency; **Onto
  transparent** says what a pixel does when its row entry would.
- **Apply Translation** bakes a ZDoom `Translation` string, as written in
  DECORATE, into an indexed image's indices, under Zandronum's or UZDoom's
  arithmetic, over the same layers and selection as Apply Colormap. While
  the text does not parse, the dialog names the clause at fault.
- Greyscale (`Ctrl+Shift+G`), Greyscale Mix, Colorize, Sepia
  (`Ctrl+Shift+E`) and Tint are described together on the indexed palettes
  page.

## Tone

![The Tone adjustments, each applied to one dull test image](images/09-whole-image-tone.png)

*Each Tone adjustment applied to the same dull, warm test image.*

- **Brightness / Contrast** (`Ctrl+Shift+T`) makes every colour lighter or
  darker, and stretches or flattens it around mid-grey. Its **Method** picks
  how contrast moves a colour: **Per channel** stretches each of red, green
  and blue on its own, so raising contrast makes strong colours stronger;
  **Shift together** moves all three by the same amount, set by the colour's
  brightness, so the gaps between its channels stay put until one clips, and
  raising contrast slides a strong colour to white or black as a block, as
  in Paint.NET.
- **Curves** (`Ctrl+Shift+M`) remaps channels through a curve you draw; it
  has its own section on the indexed palettes page. It has a **Preset** row
  too, and Undo beside the curve takes a preset back.
- **Levels** (`Ctrl+L`) sets each channel's input black and white points,
  its midtones and its output range, against a histogram of the image.
  Gamma above 1 darkens the midtones and below 1 brightens them, as in
  Paint.NET; Preferences > General can number it the other way, as in
  Photoshop, without changing what a preset does. Macro and Recolour
  Wizard step lists always show the Paint.NET number.

  ![The Levels dialog with input black 70 and white 200, its controls numbered 1 to 7](images/09-whole-image-levels.png)

  *Levels stretching a dull image: input black 70, white 200.*

  1. **Preset**, at the top, works as in the other dialogs, and a preset
     saved here holds all four channels, whichever is showing.
  2. **Channel**: the RGB setting applies on top of the separate Red, Green
     and Blue ones.
  3. **RGB changes brightness only**: brightening with the RGB gamma also
     pales the colours, in Paint.NET too; tick this to brighten without
     paling them, except a colour brightened past what it can hold, which turns
     paler (a bright red turns pink) rather than changing hue. The RGB
     output black and white, and Red, Green and Blue, still change each
     channel.
  4. **Input** black, gamma and white: drag the markers or type them.
  5. **Pick from image** sets points from a pixel you click on the canvas:
     **Black** sets each colour channel's input black to that pixel's
     level, so it turns black; **White** does the same for the input white;
     **Grey** sets each colour channel's gamma so that pixel comes out
     neutral grey at the same brightness. They read the original image,
     not the preview, and set Red, Green and Blue, never RGB. Picking needs
     X11.
  6. **Output** black and white.
  7. **Auto** offers **Auto Contrast**, **Auto Level** and **Auto Level and
     Midtones**, each setting every channel to what that command would,
     below, so you can fine-tune from there (Auto Level and Midtones also
     sets each channel's gamma; Auto Contrast unticks RGB changes
     brightness only, so OK matches the command); Cancel still leaves the
     image alone.
- **Exposure** brightens or darkens in stops (EV). +1 EV doubles linear light;
  -1 EV halves it. It does not double or halve the stored RGB numbers.
- **Shadows/Highlights** changes the darker and brighter tone ranges separately.
  Raise **Shadows** to open dark tones or lower **Highlights** to tame bright
  tones. It leaves black, the middle tone and white anchored. Neither this nor
  Exposure can recover detail already clipped in the source.
- **Auto Level** (`Ctrl+Shift+L`) runs straight away, with no dialog. It
  stretches red, green and blue each to the full range, ignoring the
  faintest 0.5 % of each channel at either end so one stray pixel cannot
  hold the range open. Stretching the channels separately also takes out a
  colour cast. Fully transparent pixels are not counted, and with a
  selection on a truecolour image only the selection is measured and
  changed.
- **Auto Level and Midtones** runs straight away too. It does Auto Level's
  stretch, then moves each channel's midtones so its average lands on
  middle grey, which brightens a dark image and darkens a washed-out one.
  Balancing every channel to grey also takes out the image's overall
  colour, more firmly than Auto Level does. Use it on a dark or
  washed-out photo; on art whose tint matters, use Auto Contrast, below,
  which keeps it. It counts and clips the same way as Auto Level.
- **Auto Contrast** runs straight away too. It stretches the image to the
  full range with one table for all three channels, so the colour stays
  as it was: a red tint stays red, only darker darks and brighter lights.
  Use Auto Level to take out a colour cast, Auto Contrast to keep a tint
  that is meant to be there. It counts and clips the same way as Auto
  Level.
- **Posterize** reduces the image to a few flat bands of
  colour. **Per channel**, the default, gives red, green and blue a number
  of levels each; with **Linked** ticked the three move together. **Luminance**
  bands brightness alone into **Luminance levels** levels and keeps each
  colour's hue, so a saturated red and
  a dark grey of the same brightness land in the same band. The counts the
  chosen mode does not use keep their values for when you switch back.
- **Threshold** assigns one output below the cutoff and the other at or
  above it. Choose **Brightness** (rounded luma), **Red**, **Green**, **Blue**
  or **Alpha** as the source. Drag the marker on the input histogram or type
  a cutoff from 0 to 255. The histogram counts only selected pixels on the
  active layer, weighting feathered coverage on truecolour images, even
  when the adjustment applies to several layers. Large truecolour regions
  use a sampled histogram; the cutoff itself is still exact.

  ![The Threshold dialog, its cutoff marker at 110 under the brightness histogram](images/09-whole-image-threshold.png)

  *A brightness cutoff of 110, black below and white at or above.*

  On truecolour images the outputs start at black and white. Brightness
  and the RGB channels preserve alpha and leave fully transparent pixels
  alone. Alpha mode counts transparent pixels and assigns opaque colours,
  making a visible mask. **Alpha Threshold** instead changes alpha alone.
  Feathered selections can blend the output with the original at the edge.

  On indexed images Threshold writes two palette positions, not new palette
  entries. **Auto** takes the darkest or lightest opaque entry, or falls back
  to visible entries, then to all entries if none is visible. Ties use the
  lowest index. Brightness and RGB leave fully transparent source indices
  alone; Alpha includes them. Any written index takes its palette entry's
  alpha, so a fully transparent output erases. **Use Drawing Colours** copies
  the primary colour or index to Below and the secondary to At or above.
  Presets keep explicit indices as positions, and resolve Auto separately for
  each image. An explicit index absent from an image's palette is refused.

## Animation

These three work across the frames of an animation rather than on the active
layer alone, so each needs at least two visible layers. Frames are counted
the way [Frame View](06-layers-and-history.md) counts them: the bottom layer
is the first frame, and a hidden layer is a skipped frame that is left
untouched and not counted. Every frame they change is undone in one step.
Hue Shift per Frame and Frame Jitter have no preview.

- **Gradient Map per Frame** runs Gradient Map over every frame, sliding the
  gradient further along each time, so one gradient animates fire, water or
  lava. The dialog is Gradient Map's with a Frames tab first.
  **Full cycle** moves each frame by 256 steps divided by the number of
  frames, Forwards or Backwards, so a looping animation comes back to where
  it started; it always wraps, whatever Wrap says. Set Full cycle to Off to
  choose the **Offset per frame** yourself, and Wrap decides whether the
  gradient comes round or runs out at its end. Every frame is written, the
  first included. The hard edge where the gradient wraps disappears when its
  two ends match, or with Repeat 2 and Mirror. The Preset list is Gradient
  Map's own, imported presets included, and a preset saved here holds the
  look but not the timing. The preview shows the active frame, so turn
  [Frame View](06-layers-and-history.md) on to see it: otherwise the frames
  above can hide it. A hidden active layer has no preview. A selection limits
  every frame to the same area. It is truecolour only, because every frame of an indexed image shares one
  palette. A still image needs its layer duplicated into frames first.
- **Hue Shift per Frame** turns each frame's hue one Step further than the
  frame before it, so the first frame keeps its colours, the second turns
  by one step, the third by two, and so on. **Full cycle** sets the step to
  360 degrees divided by the number of frames, so a looping animation
  comes back round to where it started. Step is ignored while Full cycle is
  on. A selection limits every frame to the same area. It is truecolour only,
  because every frame of an indexed image shares one palette and so cannot
  take a hue of its own.
- **Frame Jitter** moves every Nth frame Across and Down by up to 4 pixels.
  With Every at 2 it moves the second frame, the fourth, and so on, and the
  default of 1 pixel down gives a sprite an idle bob. The whole layer moves,
  whatever is selected. Whatever moves past an edge is cut off rather than
  wrapped round, and the strip left behind is made transparent (on an
  indexed image, the palette's transparent index), so it is refused on a
  palette with no transparent entry. The sprite offset does not move.

## Blur and Sharpen

![The Blur and Sharpen filters, each applied to one grainy test image](images/09-whole-image-blur.png)

*Each blur and sharpen filter applied to the same grainy, speckled test image.*

- Anti-alias is explained on the [Tools](02-tools.md#sprite-work-defaults-not-options) page, beside the
  tool option of the same name.
- **Blur** softens the image with a Gaussian blur of the given radius.
- **Box Blur** averages every pixel in a square around each destination with
  equal weight. Try it for even softening instead of Gaussian's centre-weighted falloff.
- **Local Contrast** changes brightness relative to nearby pixels on a
  truecolour layer. Use positive **Amount** to increase contrast or negative
  to soften it. **Radius** controls how far it looks for neighbours, including
  outside a selection. Transparency is unchanged and fully transparent
  neighbours do not weigh in. Turn on **Preview** to see the exact result.
- **Motion Blur** sweeps pixels along a straight line. Set **Distance** in
  pixels and **Angle** clockwise from right. Untick **Centred** to leave a
  trail in the chosen direction instead of spreading equally both ways.
- **Radial Blur** spins pixels along arcs around **Centre X/Y**, with **Angle**
  setting the total sweep. Try it to suggest a spinning wheel.
- **Sharpen** hardens detail with an unsharp mask. It sharpens colour only
  and leaves the silhouette exactly as it was, unless you tick Sharpen
  transparent edges to tighten the alpha edge too.
- **Surface Blur** smooths grain without averaging through strong colour
  edges or changing alpha. **Radius** sets the reach; **Threshold** excludes
  neighbours that differ by that much in any RGB channel. A threshold of 0
  leaves the image unchanged. Strong isolated noise can survive; try Median
  or Despeckle (under Noise) for that. Surface Blur is truecolour only.

- **Zoom Blur** stretches pixels outward along rays from **Centre X/Y**.
  **Amount** is a percentage of the distance to the centre, so it stretches
  marks farther from the centre more. Try it to suggest a camera zoom.

For Zoom and Radial, centre values of 0% place the centre halfway across that
axis; -100% and +100% move it to opposite edges. A higher **Sample limit**
smooths long trails but costs time. Large images use a lower ceiling for both
Preview and Apply, so long trails can show repeated outlines. Turn on **Preview**
when you want to see these effects on the canvas.

A selection limits where these effects write, not what neighbours they can
read. Motion, Zoom, Radial and Box can soften a transparent silhouette;
Surface keeps it. For any of the blurs on indexed art, use
**Image > Convert to Truecolour** first.

## Distort

![The Distort effects, each applied to one test image](images/09-whole-image-distort.png)

*Each effect here but Displace by Map applied to the same test image.*

- **3D Perspective** tilts a flat image around the canvas centre so its edges
  can converge. Positive **Tilt X** tips the bottom away; positive **Tilt Y**
  tips the right away when used alone. Tilt X comes first, then Tilt Y about
  the canvas's vertical axis. **Field of view** is measured across the flat
  canvas diagonal. Higher values make near edges larger relative to far edges
  at the same tilt. Field of view alone does nothing if both tilts are zero.
- **Dents** bends straight lines around uneven patches. Increase **Scale** to
  space the broad bends farther apart, **Strength** to allow more displacement,
  or **Roughness** to add finer bends. Zero Strength leaves the image unchanged.
- **Displace by Map** moves pixels by a map you paint instead of a seed. It
  heads this submenu and has its own section above.
- **Frosted Glass** scatters nearby pixels like textured glass. **Scatter radius**
  limits how far away a source pixel can be; zero bypasses the effect. On
  truecolour, **Softness** blends that source pixel with its eight neighbours,
  extending the read by one pixel on each axis and softening alpha edges too.
  Zero Softness copies the source pixel exactly (with a hard selection). Indexed images always copy one
  exact palette index, so Softness is unavailable. There is no Sampling control.
- **Jitter / Displacement** moves existing pixels using a repeatable random
  field. In **Jitter**, try Amount 3 px and Spacing 1 px for a rough edge, then
  increase Spacing to 12 px to move patches together. In **Melt**, try Amount
  12 px, Spacing 4 px and a 90° angle on a sprite with clear space below it.
  Melt slides bands down by different distances, making drips. Everything along
  one line of the flow moves the same distance, so a hole moves rather than
  smears. Set Melt angle to 0° to flow right, 180° left or 270° up. Reuse
  the **Seed** or save a preset to repeat the pattern. Wrap wraps source reads,
  not the random field itself. To choose where and how far pixels move
  instead of leaving it to a seed, use Displace by Map, above.
- **Kaleidoscope** reflects a source wedge around the centre without changing
  its radial scale. **Segments** counts mirrored pairs: 4 makes eight wedges.
  The source wedge always starts at the ray pointing right and extends clockwise
  by 180° divided by the number of segments. **Rotation** turns the output
  pattern clockwise at positive angles without turning that source wedge.
  Moving the centre moves both the source wedge and the pattern. Wrap and Mirror
  affect reads past the canvas edge; neither makes the output a seamless tile.
- **Polar Coordinates** bends the image around a centre. **Rectangular to
  Polar** wraps a strip into a ring: the top row becomes the centre, the
  bottom row the rim, and the left and right edges meet at 12 o'clock, with
  the strip running anticlockwise from there. **Polar to Rectangular** unrolls
  such a ring back into a strip. **Radius** sizes the ring as a percentage of
  half the shorter canvas side (142% reaches a square's corners), and positive
  **Rotation** turns the ring clockwise. To put the top row at the rim
  instead, rotate the image 180° first. Edge decides what lies past the rim;
  the 12 o'clock seam always blends across. A round trip is not exact.
- **Sine Wave** shifts rows horizontally and columns vertically. Each tab has
  its own amplitude (pixels to shift), wavelength (pixels between repeats)
  and phase (where the cycle starts). At zero amplitude that axis stays put.
- **Skew** slants a rectangle into a parallelogram around the canvas centre.
  Positive **Horizontal** shifts lower rows right; positive **Vertical**
  shifts columns on the right down. Horizontal comes first, then Vertical,
  with only one resample.
- **Swirl** curls pixels inside a radius with soft falloff. Its radius is a
  percentage of half the shorter canvas side, and the rim stays fixed.
- **Twist** rotates around a centre with a linear falloff to the farthest
  corner. For either twist or swirl, positive angles turn clockwise and
  negative angles turn anticlockwise.

For the radial effects (Kaleidoscope, Polar Coordinates, Swirl, Twist, and
Wobble in the next section), **Centre X** and **Centre Y** move the centre away
from the middle; -100% and +100% reach the outermost pixel centres. A selection
limits where the effect writes, not which source pixels it can read, and the
selection itself stays put. Distort does not resize the canvas, change the
palette, or move sprite offsets. Skew, 3D Perspective and Polar Coordinates
can clip pixels at the canvas edge. Enlarge the canvas first if you need room for the result,
or use **Move Selection** to reposition it after applying the effect.

For 3D Perspective, Dents, Displace by Map, Frosted Glass,
Jitter / Displacement, Kaleidoscope, Polar Coordinates, Sine Wave, Skew, Swirl, Twist, Vanishing
Point and Wobble, **Edge** controls reads beyond the source canvas. **Clamp** repeats the nearest edge, **Wrap**
reads from the opposite edge, **Mirror** reflects without repeating the last
pixel, and **Transparent** reads clear pixels. 3D Perspective, Polar Coordinates and
Skew default to Transparent so uncovered corners show what is behind the layer. On an indexed
image, Transparent falls back to Clamp if there is no fully transparent
palette entry. Indexed images always copy exact palette indices. The other
Distort effects with a **Sampling** control default to **Nearest Neighbor**,
which reads one source pixel without blending. A feathered selection can
still blend the result with the original layer. On truecolour, choose
**Bilinear** to blend nearby pixels, or **Supersampling** (where offered) to
average four blended samples per pixel for further smoothing at a higher cost.
Reuse the **Seed** or save a preset to repeat the pattern in Dents and Frosted
Glass. Wrap wraps their reads, not the displacement patterns.

For a 64×64 repeating flat, try Sine Wave with Wrap, horizontal amplitude
4 px and wavelength 32 px, leaving vertical amplitude at 0. The wave then
repeats twice over the tile. Change Phase for another frame (0° and 360° are
the same). Save a setup in the effect's named presets to reuse it.

## Distort, continued

![More Distort effects, each applied to one test image](images/09-whole-image-distort-continued.png)

*Each effect in this section applied to the same test image.*

- **Vanishing Point** makes the picture recede toward a point on a horizon.
  Choose **Near edge**: Bottom for a floor, Top for a ceiling, or Left or
  Right for a wall. **Vanishing X** and **Vanishing Y** place the point in
  percentages of the canvas, measured from the left and top. Try 50% on both
  axes to recede toward the centre, or Bottom with Vanishing Y at 0% to
  recede toward the top. The horizon passes through the point, parallel to
  the near edge. It can touch the opposite edge, but if it meets the near
  edge, the whole canvas takes the beyond-horizon fill.
  **Far edge** sets how wide the picture's far edge is relative to its near
  edge: 25% makes it a quarter as wide. **Edge** defaults to **Wrap**, tiling
  the picture all the way to the horizon. Choose **Transparent** instead to
  show just the converging shape, like a road.
  **Beyond horizon** sets what appears on and past the horizon itself:
  **Transparent** leaves it clear, or **Fill** uses **Fill colour** on
  truecolour and **Fill index** on indexed images. **Fog** blends the plane
  toward that same colour or transparency as it recedes. The percentage is
  the amount of blending at the picture's far edge; 0% turns fog off.
  **Filtered** is the default Sampling on truecolour and reduces moiré in the
  distance. For crisper pixel art, try **Nearest Neighbor** or **Bilinear**.
  Indexed images always use Nearest Neighbor and cannot use Fog. With no
  fully transparent palette entry, Beyond horizon uses Fill index, and a
  Transparent Edge uses Clamp.
- **Wobble** ripples in concentric rings. Amplitude sets how far a ring moves
  along the radius, alternately outward and inward, wavelength the spacing, and phase the start of the cycle.
  The centre stays fixed, even if the phase is not zero. Its Centre, Edge and
  Sampling work as described under [Distort](#distort) above.
- **Panel Shift** moves pixels by whole amounts and wraps them at the opposite
  canvas edge. In **Wrap**, positive horizontal and vertical offsets move
  right and down. **Slices** gives each band a seeded thickness and shift:
  horizontal bands slide left or right, and vertical bands slide up or down.
  **Max Band Thickness** caps how thick a band can be (the last one ends at
  the canvas edge), and **Max Shift** how far each band can move either way;
  at 0 nothing moves. Both modes copy exact palette indices or whole RGBA
  pixels from the same layer (with a hard selection). A selection limits the destinations, not the pixels it can copy.
  Save the seed in a preset to repeat a slice pattern. For a whole-image
  move including its sprite offsets, use **Image > Offset...**; for a plain
  whole-layer move, use **Layers > Offset Layer...**. Their **Half** button
  brings the opposite edges together to check a texture seam.
- **RGB Split** wraps each colour channel separately, horizontally or
  vertically. It leaves alpha and hidden RGB alone and never borrows colour
  from fully transparent pixels. **Scanlines** darkens every other canvas row,
  even with all three shifts set to zero. RGB Split is truecolour only.

## Edges

![The Edges effects, each applied to one test image](images/09-whole-image-edges.png)

*Each Edges effect applied to the same test image. Bleed Edges is left out: it changes nothing you can see.*

- **Bleed Edges** copies the nearest opaque colour into the transparent
  pixels within **Distance** pixels of the artwork, leaving them transparent: only the
  colour stored *under* them changes, so the image looks the same afterwards.
  It matters in an engine that filters textures (GZDoom with texture
  filtering on, mipmaps, texture atlases): the filter blends in the colour
  under the transparent pixels at a sprite's edge, and the black usually
  stored there shows as a dark fringe. Run it on a truecolour sprite or
  texture before exporting it for such an engine. While the dialog is open,
  **Show bled colour** displays the band it writes as if it were opaque, so
  you can watch it grow with Distance; OK still leaves it transparent.
- **Drop Shadow** casts the silhouette behind itself, moved by Distance in
  the direction Angle names (0 points right, 90 down) and softened by
  Shadow Radius, with **Opacity** setting its strength. On a truecolour
  image the shadow is real partial alpha in **Shadow colour**; on an
  indexed one it is a dithered pattern of the **Shadow index** you pick,
  since an index cannot be partly transparent. **Only Draw Shadow** leaves
  the shadow and removes the artwork.
- **Edge Detection** finds colour boundaries or a silhouette on the layer
  being edited. A selection limits where it writes, not where it looks for
  neighbours. At the canvas boundary it repeats the nearest pixel.
  - **Operator** chooses Sobel, Prewitt, Scharr, Laplacian or Thin (Canny-style).
    Thin smooths first and keeps only local peaks; it does not trace chains of
    weak edges. **Source** can be Brightness, Colour channels (which also finds
    differences at equal brightness), or Alpha (which ignores colour).
  - **Direction** can look across all edges or across them at One angle:
    0 detects vertical edges, 90 horizontal ones. Laplacian ignores the angle.
    **Threshold** rejects weak edges; **Grow by** widens the remaining lines.
  - On truecolour, **Grey magnitude** and **Dark lines on light** keep the
    original alpha. **Coloured edges on transparent** replaces the region with
    an edge image. **Ink over original** paints the chosen Ink colour over the
    detected pixels. **Use Primary** copies the current drawing colour into
    Ink colour without changing Output.
  - On indexed images the effect writes the exact **Edge index** only where
    it finds an edge, without changing the palette. A transparent index erases
    those pixels. **Use Primary** copies the primary palette index. Try Thin,
    Colour channels and Grow by 0 with a visible Edge index, then toggle
    **Preview** to compare. Presets and macros keep both output settings and
    use the target image's kind, not a conversion of the other kind's swatch.
- **Feather Alpha** fades the edge of the opaque region inward, from nearly
  transparent at the edge to untouched Radius pixels in, so it can only
  make pixels more transparent. For an outward feather, run Morphology's
  Dilate first. It changes pixels; to soften only the selection's edge, use
  Edit > Feather Selection (see
  [Selections and Moving](05-selections-and-moving.md)).
- **Glow** lays a blurred, brightened copy of the layer over itself for a
  bloom. **Radius** sets how far the bloom reaches, **Brightness** how much
  the copy is lifted, and raising **Contrast** isolates the highlights that
  bloom. With Spread past edges off, only pixels that already exist light
  up; on, the halo grows outward into the transparent margin.
- **Morphology** grows (Dilate) or shrinks (Erode) the opaque region by a
  Width by Height block. New pixels copy their nearest opaque neighbour,
  and eroded ones simply become transparent. Even sizes round up to the
  next odd one, so the block always has a centre. With **Linked** ticked,
  Width is used for Height too. Erode does nothing on an indexed image
  whose palette has no transparent entry, since there is nothing to erode
  to.
- **Outline** adds a ring of one colour, Thickness pixels wide, around a
  shape. It is not Paint.NET's effect of the same name, which sharpens
  edges instead.
  - **Shape from** decides what is ringed: every opaque pixel (the
    default), or only those at least as opaque as the Threshold, at least
    that bright, or darker than it. A transparent pixel is never part of the
    shape, whatever colour it hides.
  - **Position** Outside rings the shape and never paints over it (Inner
    lines aside). It never covers the shape, but it can cover artwork left
    out of it: darker artwork under Luminance at least, lighter artwork under
    Luminance below, and less opaque artwork under Alpha at least. Inside
    draws the ring over the shape's own edge instead. A shape touching the
    image's edge is ringed there too, so on an image with nothing
    transparent, Inside draws a border.
  - **Corners** Square fills the ring's corners; Cut leaves them out, so a
    one-pixel ring meets the shape only edge to edge, the usual pixel-art
    outline.
  - **Inner lines** also draws a line wherever two colours of the shape
    meet, on the darker side (by brightness): every shape pixel within
    Thickness of a lighter one, following Corners. Two different colours of
    the same brightness get no line. With One colour, a pixel already in the
    outline colour does not count as a lighter neighbour, so existing lines
    do not spread. For an edge line plus lines
    between every colour region, use Position Inside, Thickness 1, Corners
    Cut, Colour One colour and Inner lines.
  - **Colour** One colour uses the colour you pick, a palette index on an
    indexed image. Darkened neighbour gives each ring pixel a darker shade
    of the shape pixel beside it, by Darken by percent. On an indexed image
    that shade is the closest colour the palette already has, never a
    transparent entry; where the palette has nothing darker nearby, the
    ring takes the neighbour's own colour. An inner line pixel takes a
    darker shade of itself.
  - **Fill interior** fills the shape as well, for a solid silhouette, and
    at Thickness 0 gives the silhouette alone. Drop Shadow gives the same
    silhouette at Distance 0, Shadow Radius 0 and Opacity 100 with Only Draw
    Shadow ticked. It has no effect under Darkened neighbour, since darkening a
    whole shape is a brightness change, not an outline.

## Noise

![The Noise filters, each applied to one grainy, speckled test image](images/09-whole-image-noise.png)

*Each noise filter applied to the same image, grainy above, speckled below right.*

- Add Noise and Scatter Colours are described on the indexed palettes page,
  because each has something specific to say about palettes.
- **Despeckle** replaces small connected islands of exactly the same colour
  or palette index. Set **Max area** in pixels. Diagonal neighbours count as
  connected; a speck is replaced only when enough of its boundary agrees on
  one replacement of the same opacity. Turn on **Remove detached specks**
  to erase small islands completely surrounded by transparency. It is for
  discrete specks, not continuous grain, and it leaves existing holes alone.
- **Median** removes hot or dark pixels but can take one-pixel details with
  them. Within **Radius**, it uses only neighbours of the same opacity. In
  truecolour, **Percentile** ranks each RGB channel separately, so the result
  need not be a colour found in the window. Use 0 for channel minima, 50 for
  the median (the higher middle value when there are two), or 100 for maxima.
  On indexed images the most frequent index wins instead, and a tie keeps
  the original index. Percentile does not apply there.
- **Simplify Regions** flattens noisy, photo-sourced or upscaled art into
  clean single-colour areas. Pixels are first grouped: **Group by** Tone
  bands cuts brightness into **Levels** equal bands, Exact colour groups only
  identical values (Levels is then unused). Every connected area smaller than
  **Min area** merges into the neighbour it shares the most edge with,
  smallest first, until none is left; an area with no neighbour, such as one
  ringed by transparency, stays. **Connect diagonals** counts pixels touching
  only at a corner as one area, so a thin diagonal line stays whole, though a
  corner alone never makes two areas neighbours. Each final area is then
  filled with one colour: **Fill** Mean colour averages it (faint pixels count
  for less), Most common colour uses the colour it holds most of, so no new
  colour appears. Alpha is left as it was, and fully transparent pixels are
  never part of an area. On an indexed image each area takes its most common
  index instead, so Fill is hidden and the palette is untouched; a pixel
  moving to that index takes that entry's opacity too, and a pixel whose
  index is past the palette's end is left alone. Unlike Despeckle, which
  replaces only exact-colour specks of up to 8 pixels and is fast on any
  size, the merge is global: a very large, very noisy image can take a minute
  or more, so the build runs in the background while Preview is on.
- **Reduce Noise** is for continuous grain in photos and scans and for
  blocky JPEGs; Despeckle and Median handle isolated specks. It averages
  each pixel with others nearby whose 3x3 surroundings look alike, so grain
  evens out while edges and repeating texture survive. **Strength** smooths
  brightness grain and **Colour Noise** smooths colour speckle separately:
  colour usually takes more smoothing, and 0 leaves that part alone.
  **Search Radius** is how far to look for similar surroundings; larger is
  smoother and slower. **Remove JPEG Artifacts** first softens small steps
  along the 8x8 block edges a JPEG leaves, wherever the image shows such a
  grid (it is found even on a cropped image), and keeps larger steps as real
  edges; with Strength and Colour Noise at 0 it does only that. Transparent
  pixels keep their colour and partly transparent ones count for less. It
  opens with Preview off, since a large image takes a second or more per
  change; turn Preview on to judge it. Truecolour only: on an indexed image
  convert to truecolour first, or use Despeckle or Median.

Median, Despeckle and Simplify Regions never change the palette. A selection
limits where they write, not which neighbours they read: Simplify Regions
forms its areas from the whole layer, so an area crossing the selection's
edge is filled with the colour of the whole area.

## Render

![The Render effects, each run on one test image](images/09-whole-image-render.png)

*Each Render effect but Clouds run on the same test image.*

- Clouds is described on the indexed palettes page, because it has
  something specific to say about palettes.
- **Grid** draws over the layer without changing pixels between lines. Set the
  cell width and height in pixels, the major line width, and the offsets from
  the image's top-left pixel. Positive offsets move right and down. **Divisions**
  adds single-pixel minor lines; leave it at 1 for major lines only.
- **Checkerboard** fills alternating rectangular cells **Cell width** by
  **Cell height** pixels. Colour A starts at the image's top-left pixel;
  cells at the far edges can be partial.
- **Stripes** fills two alternating bands, each with its own width measured
  across the band. **Angle** 0 is horizontal, 90 is vertical, and 45 rises to
  the right. Band A starts at the image's top-left pixel.
- **Maze** fills with walls and connected passages. **Cell size** is the target
  pitch including the wall; cells stretch or shrink to fit the image.
  **Wall width** sets how thick the walls are. If there is no room for even
  one passage, the result is all wall. With **Tileable**
  off, the maze has closed outer walls. With it on, one passage crosses each
  seam when the whole canvas repeats. Set **View > Tiling** to **Both** to
  see adjacent copies. **Seed** is drawn on open. Type another
  number to change the layout; presets and macros store the actual number.

These four patterns are under **Effects > Render**. A selection clips the
writes without moving the pattern's origin or changing the Maze's canvas
dimensions. Truecolour colours replace RGBA, including transparency, rather
than painting over the old pixel; feathered selections blend at their edges.
Each pattern has a colour field per part (Colour A and B, Line colour,
Wall and Passage colour) for a truecolour image and a matching index field
for an indexed one; the other kind is greyed. On indexed layers, the fields
write [palette indices](03-indexed-images-and-palettes.md). An index past
the end of an image's palette writes its last entry, and the number you
typed is kept for the next image.

## Stylize

![The Stylize effects, each applied to one test image](images/09-whole-image-stylize.png)

*Each Stylize effect but Style Transfer applied to the same test image.*

- **Style Transfer** copies another image's texture onto the layer. It heads
  this submenu and has its own section above.
- **Crystallize** makes a mosaic of solid polygonal cells. **Cell Size** sets
  how far apart the cell centres are on average, not the width of each cell.
  At 0% **Irregularity**, the centres lie on a regular grid and Seed has no
  effect. At 100%, each centre can land anywhere within its own grid block,
  not anywhere in the image. The same settings and image dimensions repeat
  the layout. **Seed** is picked once when the dialog opens; **Restore
  Defaults** returns to that draw. Presets and macros keep the exact seed.
- On truecolour layers, each cell averages opacity and weights its colour by
  opacity, so hidden colour does not count. This can soften or shift a
  transparent edge. On indexed layers, the most common palette index in the
  cell wins (the lowest index wins a tie), even if it is transparent. The
  palette stays unchanged. A selection limits the writes, not which pixels
  contribute to each cell; a feathered edge blends the result into the original.
- **Dither** gives the active layer or selected layers a reduced-colour look
  while keeping the document truecolour. Bayer and Blue Noise use repeating
  screens; Floyd-Steinberg and Atkinson spread rounding error to later
  pixels. Halftone Dots and Lines let you set the spacing and clockwise
  angle. Rotated patterns are anchored to the image origin, not the view or
  selection, so adjacent selections can use the same screen phase. For large
  diffusion runs, turn Preview on to request the exact full-resolution scan.
- **Target** chooses levels per RGB channel, luma levels (brightness with
  hue retained where possible), two RGB colours, the image's former palette,
  or a loaded palette. Under two colours, **Use Drawing Colours** copies the
  primary and secondary colours in, ignoring their alpha. **Dither Strength** at 0% still quantizes to the target;
  it removes the pattern or propagated error, not the colour reduction.
  **Alpha** preserves transparency by default, or dithers partial alpha
  separately to transparent or opaque. Already-transparent pixels stay
  untouched. A feathered selection blends the effect back into the source,
  so its edge can contain intermediate colours or alpha even in 1-bit mode.
- **Emboss** raises the image into relief, lit from the **Light from**
  angle, with **Height** setting how wide the bevel is and **Amount** how
  strong the relief is (at 100% a full black-to-white step reaches white). The **Brightness**
  source treats bright areas as high, so interior shading and the shape's
  edge both catch the light; **Silhouette** reads transparency alone, so
  only the outline is bevelled. The **Grey relief** style is the classic
  grey emboss; **Shade colours** lays that same relief over the image in
  Hard Light, so it keeps its colours. It is truecolour only, and works on
  the selection if there is one. For a metal bevel, run Emboss with Shade
  colours and Silhouette, then Metallize, so the bevel takes the
  material's colours.
- **Bevel** shades an inward band of the layer without changing its alpha.
  **Shape from: Layer silhouette** follows visible pixels, including hole
  edges and the canvas border. A selection clips the edit but does not add
  new edges in this mode. **Selection** shapes the bevel from the selected
  visible pixels, using the 50% outline of a feathered selection; with no
  selection it uses the layer silhouette. **Width** sets the reach in image
  pixels and **Depth** sets the strength. **Light from** is clockwise from
  the right (225 degrees is upper left). **Flat** keeps the same strength
  across the band, **Round** fades inward, **Ridge** reverses the inner half,
  and **Pillow** softens both ends.
- On truecolour layers, Bevel tints toward **Highlight colour** or **Shadow
  colour**; their swatch alpha controls the tint, not the layer opacity. On
  indexed layers, use the Palette panel to find a ramp and enter its two
  endpoints as **Shadow index** and **Highlight index**, in either order.
  Bevel moves only indices inside that range and only to entries with the
  same alpha. A number past the palette uses its last entry. The default
  0 to 0 range does nothing; save a configured range with **Preset** to reuse
  it on images with the same ramp layout.
- **Extremes Gradient** shades along paths through the visible pixels of the
  active layer or selection. Transparent pixels and gaps in the selection block
  the gradient. Use it to shade around a hole or along a winding shape; use
  **Gradient Map** when every pixel of the same brightness should get the same
  colour regardless of its position. **Find extremes by** uses luminosity or,
  on truecolour layers, alpha. **Extreme tolerance** widens the seed bands.
  Lower **Ramp rate** confines highlights; higher values spread them. Lower
  **Dark anchoring** for a radial falloff, then use **Radial source** on the
  **Falloff** tab to shift its origin from the high end toward the low end.
  On truecolour, **Sampled colours** uses the average colours at the two ends;
  **Custom gradient** enables the **Gradient** tab for your stops and midpoints.
  On indexed layers, set **Low index** and **High index** on **Output**. Both modes preserve
  alpha. **Strength** mixes the new colours with the original or uses ordered
  coverage on indexed layers. **Preview** starts off because even a small
  view needs the whole affected region to find the paths.
- **Oil Paint** smooths fine detail into broad patches while keeping strong
  colour edges. **Brush radius** sets how far it looks for similar colours;
  large radii can look blocky. **Strength** mixes the result with the
  original, and 0% leaves the layer unchanged.
- **Pastel** follows local brightness contours with short strokes and a light
  chalk wash. **Stroke radius** controls how far a stroke samples on each
  side. **Grain** adds chalk texture along each stroke and finer paper grain;
  0% keeps the strokes and wash. **Strength** mixes the entire result with
  the original. **Seed** repeats the grain and is picked once per opening.
  **Restore Defaults** returns to that draw; presets and macros keep the
  literal seed.
- Both effects preserve transparency and leave fully transparent pixels
  untouched. A selection limits where they paint, not which neighbours
  contribute. They mix new colours, so use **Image > Convert to Truecolour**
  first on indexed images.
- **Pixelate** turns each Cell Size square into one flat block. With
  Downsample on **Nearest** the block takes the colour already at its
  top-left corner (exactly, with a hard selection); **Average** takes the block's mean colour, weighted by
  transparency, and is truecolour only (greyed on an indexed image). The
  blocks line up with the image's own corner, not the selection's, so
  pixelating two neighbouring selections gives one continuous grid.
- Quantize is described on the indexed palettes page too, since it snaps a
  truecolour image's colours onto the palette it had before conversion.
- **Vignette** fades exposure toward the edges of a truecolour image. Negative
  **Amount** darkens and positive brightens. **Size** sets where the fade starts;
  **Softness** sets how gently it reaches full strength. **Center X/Y** move the
  centre within the image, regardless of the selection. Transparency is unchanged.

## Texture

![The Texture effects, each applied to one test image](images/09-whole-image-texture.png)

*Make Seamless, Normal Map and Relight applied to the same test image.*

- **Synthesise Texture** grows a new texture from a sample of the layer. It
  heads this submenu and has its own section above.
- **Make Seamless** brings another part of the image into a border band, so
  the image tiles on both axes or one, as **Tile on** says. **Band** sets
  how deep from each edge the replaced band reaches, at most one pixel less
  than half the shorter side; an image too small for any band is refused.
  The outer band is replaced, which is the price of it tiling. The default **Cut** blend swaps the two along the
  line through the band where they agree most, so a brick or a crack is not
  ghosted. **Dither** fades between them in a dot pattern. Each picks one
  side or the other per pixel (inventing no colour, with a hard selection)
  and so works on an indexed image; **Smooth**
  mixes them and is truecolour only. **Take from** says where the band's
  new content comes from: **Centre** is half the image away, and **Best
  match** looks for the distance at which the image agrees most with its own
  border, which keeps brick courses or planks in step across the seam. A
  strict pattern cropped off its repeat (a checkerboard cut mid-square)
  cannot be blended into tiling: crop it to whole repeats first.
  **Tiled**, beside Preview, shows copies of the image around it on the
  axes it tiles while the dialog is open, so the seams can be checked
  before OK, even with **View > Tiling** off. The view goes back to how it
  was when the dialog closes, and the box remembers its last setting.
- **Smart Fill** fills the selection with patches copied from around it,
  which suits removing a detail from a textured area. Sample from picks where
  they come from: a band Sample area wide on all sides, only the sides, only
  above and below, or the whole layer. Fill direction fills from the edges
  in, from the centre out, or at random. **Patch size** is the width of the
  square patches matched and copied (an even size rounds up); larger keeps
  bigger structures whole. **Search radius**, used only with Whole layer,
  is how far from the hole to look, raised automatically for a big
  selection. **Variation** at 0 always copies the best match; higher picks
  at random among patches within that much of the best, and **Seed** says
  which pick (it matters only above 0 or with a Random fill direction).
  It needs a selection that is not the whole image and can take a while
  (with a Cancel button). It is also refused when the selection is too
  large for Whole layer to reach across. Whenever no whole patch fits where
  Sample from looks, the dialog says why under its settings and greys OK
  until you choose one that works. Its preview can
  take a few seconds to appear after each change; untick Preview to stop it.
  Under All around, Sides and Top and bottom the whole band is searched for
  every patch, so a large selection or a wide Sample area can take minutes
  or longer, and the preview starts as soon as the dialog opens. The fill
  runs in the background, so untick Preview or press Cancel to stop it, then
  shrink the selection or the Sample area. With a hard selection only colours
  already in the layer are written.
- **Normal Map** makes an opaque RGB normal map from height. GZDoom uses a
  normal map only with a specular map or a complete PBR material. For a simple
  specular map, make a flat mid-grey image the size of the texture. For varying
  shine, use Greyscale, then Levels or Curves, on a copy of the texture.

  The menu opens a new truecolour image from the visible composite of the
  active still image, even if the source is indexed. The source stays open
  and unchanged. To use a separately painted height layer, show only that
  layer first. Repeat and Reopen also make a new image. Macros and scripts
  instead write in place: convert to truecolour before recording for a macro,
  or call `daub.commands.convert_to_rgba` before the effect in a batch script.

  **Height from** reads brightness, red, green, blue or alpha. Transparent
  pixels don't contribute colour to height. **Depth** sets how many pixels
  high a black-to-white step is; **Smoothing** blurs the height to take out
  small bumps. **Invert height** makes dark areas high. Leave **Green channel**
  on **Up (OpenGL, GZDoom)** for GZDoom; **Down (DirectX)** reverses it.
  **Wrap around edges** samples across the border for tiling textures.

  Save the PNGs with the texture's name under `materials/normalmaps/` and
  `materials/specular/`. For short texture names, use the `auto/` subfolder in
  each, for example `materials/normalmaps/auto/MYBRICK.png`. Alternatively,
  set `normal` and `specular` explicitly in a GLDEFS `material` block.
- **Relight** moves the broad lighting on a photo-sourced texture or a large
  image to come from another side, keeping its detail, so a set of textures
  can agree on where the light is. Set **Light now from** to where the light
  comes from in the image as it is, and **Move light to** to where it should
  come from: 0 is the right, increasing clockwise on screen (Drop Shadow's
  angle is where the shadow falls, the opposite). **Strength** sets how
  strong the new shading is against the shading taken out; at 0 the old
  lighting is only taken out, evening it, which is the step before Make
  Seamless on a photo that will not tile because one side is brighter (run
  it with Wrap off). **Shading width** separates the shading that moves from
  the detail that stays: the highlights and shadows on small bevels count
  as detail and stay where they are, so this does not re-bake the bevels of
  a small Doom-style texture. Tick **Wrap around edges** for a texture that
  already tiles. Pure black stays black, transparency is kept, and it is
  truecolour only. It takes a second or two on a large image (with a
  Cancel button), so Preview starts off.
