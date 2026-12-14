# Macros

A macro is a saved list of adjustments, effects and supported commands, with
the values each operation was run with, that you can replay on another image. Work out a recolour and
outline pass on one sprite, record it once, then run it on the other forty.

## Recording

1. Open an image and tick **Macros > Record Macro**.
2. Run the adjustments and effects you want, choosing their values in their
   dialogs as usual. Each one you confirm is recorded, in order, with the
   values it was actually applied with.
3. Untick **Record Macro**. You are asked for a name, and the macro appears
   in the Macros menu straight away. The name starts as the first unused
   "Macro 1", "Macro 2" and so on, and leaving it blank keeps that name.

If another macro already has the name you type (capitals and spaces at
either end aside), you are asked whether to **Replace** it, which swaps in
the new steps and keeps any key bound to it, to **Choose Another Name**, or
to **Cancel**. The same applies to every way of saving a macro, including
Transfer Steps and the Recolour Wizard.

The Recolour Wizard records a single enabled Whole image region as ordinary
steps, one per adjustment in its recipe, exactly as if you had run each
one from its menu. Any other recipe, and every row of Apply Recolour Recipe,
records as one **Recolour Recipe** step holding a copy of the recipe. When
the macro runs, each image's regions are measured on that image's own
colours, as when you apply the recipe by hand. If the recipe refuses an
image (a Palette indices region on a truecolour image, say), that image is
left as it was and the summary names the step and region.

The step keeps running its copy if you later change the saved recipe. In
**Edit Macro** its row then reads "(differs from saved)", or "(saved recipe
missing)" once the file is gone, and **Update from Saved Recipe** replaces
the copy with the saved version. **Add > Recolour Recipe** adds a saved
recipe as a step. A recipe step's values are changed in the Recolour Wizard,
not with Edit Values. A macro holding a recipe step cannot be opened by an
older daubED.

Operations from the Adjustments and Effects menus are recorded (Color Lookup
excepted: it is greyed while recording, as is Layers > Alpha from Layer),
along with
Layers > Select Layer Above, Select Layer Below, Select Top Layer and Select
Bottom Layer, and Edit > Select All, Deselect, Invert Selection, Select by
Colour, Select Palette Range and Feather Selection, the last three with the
values you confirmed in their dialogs. Use those menu commands or their keys
while recording, not a layer row click. Painting, selection-tool gestures
(a wand click or a rectangle names a spot on this image, not on the next
one), canvas Escape, Commit and Deselect, other layer commands and the Image
menu's geometry commands are not recorded.
A dialog you cancel is not recorded. A step that happened to change nothing
on this image is recorded anyway, since it may well change the next one.
An operation run over several layers selected in the Layers panel is
recorded once, and replays on the target's active layer: a step does not
name layers. Likewise, an operation run on several images selected in the
strip is recorded once, not once per image.
Cancelling the name prompt, or recording nothing, saves nothing. Image
switches and First/Last Frame are not steps: a replay already runs once per
target image, and Top/Bottom Layer covers the common frame case. Selecting
a layer by name or running a loop over layers belongs in a script.

## Selecting a region

Every adjustment and effect works inside the selection, so a macro acts on
part of an image by selecting it first: the steps after a selection step
apply inside it.

- **Edit > Select by Colour...** selects every pixel of the active layer near
  a colour, using the magic wand's tolerance settings: one Tolerance, or Per
  channel limits on hue, saturation, value and alpha. A colour with a Hue
  limit selects a range of hues around it, and a Saturation limit a range of
  saturations. The first time it opens it takes the primary colour and the
  wand's current settings. On an indexed image every palette entry holding
  the colour is selected, duplicates included.
- **Edit > Select Palette Range...** (indexed images) selects every pixel
  whose palette index lies between two numbers, inclusive, such as a ramp of
  greens. It carries over to any image sharing the palette.
- **Edit > Invert Selection** (`Ctrl+I`) selects what the selection leaves
  out, to act outside a region instead; with nothing selected it selects
  everything.
- **Edit > Feather Selection...** softens the region's edge, and **Deselect**
  goes back to the whole layer for the steps after it.

Both dialogs outline the region on the canvas as you change their values and
say how many pixels it holds. Each has a Mode: Replace, or Add, Subtract or
Intersect with the selection already there.

**A selection step that leaves nothing selected stops the macro on that
image**, which is undone and named in the summary. Otherwise "recolour the
reds" on an image with no reds would recolour all of it. Adding nothing to a
selection, or subtracting nothing from one, just leaves it as it was.

On an indexed image, adjustments that change the whole palette (Hue /
Saturation, Brightness / Contrast and the like) refuse while anything is
selected, since a palette change cannot stop at a region's edge. Steps that
write palette indices, such as Outline, Drop Shadow or Pixelate, still work
inside it.

## Running

Every saved macro has a row in the Macros menu, below **Macros...** and above
the Scripts submenu. A row runs the macro on the active image, or asks
whether to run on all selected images when the strip has a
multi-selection; answering This Image Only also clears that
multi-selection. A row is greyed out when the macro cannot run on the
active image as it stands (a Blur step on an indexed image, say), and while
a recording is in progress. Resting the pointer on a greyed row shows the
reason beside it, as it does for any menu row whose hint is too long for the
status bar.

A saved macro can also be given a key: every macro has a row in the Macros
section of **Preferences > Keybinds**, unbound until you set one. The key
stays with the macro through a rename and between sessions. Deleting the
macro from the Macros dialog frees its key.

A macro run folds its edits into one undo entry on each image it ran on,
named after the macro. `Ctrl+Z` takes back those edits, not the layer moves,
just as clicking a different layer is not undoable. A navigation-only macro
leaves no undo entry and reports that it only moved the active layer.
After a run on several images, **Edit > Undo Across Images** takes it back
on all of them at once.

If a step turns out to be unavailable partway through (an earlier step can
change what a later one accepts, so the menu cannot always tell in advance),
the whole macro is undone on that image and the status bar says which step
refused. An image is never left half done. A long step such as Smart Fill
shows its progress, and **Cancel** stops the macro there: the steps that
already finished are kept, as one undo entry, and the status bar says where
it stopped.

## The Macros dialog

**Macros > Macros...** lists every saved macro and, for the selected one, its
steps with the values they will run with. A value the macro file does not
carry is shown with its default, marked "(default)".

![The Macros dialog with Sprite Pass selected, its three steps and their values listed on the right above the Run on choice](images/08-macros-dialog.png)

*Each step lists every value it runs with; the ones the macro left out say
"(default)".*

From here you can:

- **Edit Steps** of a macro, below, instead of recording it again.
  Double-clicking a macro does the same.
- **Rename** a macro. Only its title changes. A name another macro already
  has is refused, and the macro keeps its old one.
- **Delete** a macro, after a confirmation. This cannot be undone.
- **Run** it on the active image, on selected images, on every open image,
  or on one group. Selected images is offered and preselected when several
  thumbnails are selected; the explicit target here needs no extra confirm.

Running on a group runs on the members that are open. A closed member is
skipped, and the summary says how many were: macros never open, save or
change a file on disk themselves. Each image is undone independently if a
step refuses there, and the summary lists every image with what happened
to it. Files in the macros folder that could not be read are listed at the
bottom of the dialog with the reason.

## Editing a macro

**Edit Macro** opens from **Edit Steps...** in the Macros dialog and changes
a saved macro's steps without recording it again. Nothing is written until
you press **Save**, which saves over the same macro, keeping its name and
any key bound to it; **Cancel** leaves it as it was. Save stays greyed until
you change something, and while the list is empty: a macro needs at least
one step, so delete it from the Macros dialog instead.

![The Edit Macro dialog listing three numbered steps, Posterize selected, with Add, Edit Values, Duplicate, Remove and Move buttons beside the list](images/08-macros-editor.png)

*Steps run top first. Save stays greyed until something changes.*

- **Add** puts an adjustment, effect or command at the end, from the same
  menus Record Macro records from. An operation with values opens its dialog
  straight away, and cancelling that dialog adds nothing. With no image open,
  or one the operation cannot open on (Blur on an indexed image, say), the
  step is added without its dialog, with the values you last used this
  session, or the defaults.
- **Edit Values...** opens the selected step's own dialog, starting from the
  step's values. The canvas preview shows this step alone on the active
  image, not the image as the earlier steps would leave it. It needs an open
  image the step can run on. Select by Colour and Select Palette Range open
  their own dialogs the same way, and open on Add too; Feather Selection's
  opens with no image needed. Any other command, an operation with nothing to set, or a step this
  build cannot run has no values to edit here; the button's tooltip says why
  when it is greyed.
- **Duplicate**, **Remove**, **Move Up** and **Move Down** change the list.

Steps you did not touch are saved exactly as they were in the file, so a
value the file left out keeps following its default. A step you edit or add
is saved with every value written out. A step this build cannot run, such as
one from an addon that is not loaded, is kept and can still be moved or
removed.

## Transferring steps you already applied

Forgot to record? **Macros > Transfer Steps from History...** (also
**Transfer Steps...** when you right-click the History panel) lists what was
done to the active image, oldest first, and runs the steps you pick on other
open images, with the same values, without typing any of them in again.

![The Transfer Steps dialog listing Brightness / Contrast and Posterize ticked with their changed values, and a greyed Brush step between them](images/08-macros-transfer-steps.png)

*Two adjustments ready to transfer. The Brush step between them is
greyed: painting stays with the image it was done on.*

- **What transfers**: adjustments and effects, including addon ones and those
  run by a script, and each step of a macro that was run on the image. Each
  step is one row: its name, then each value it changed from the
  operation's default on an indented line below, and a count of the values
  left at their defaults. They are checked to start with; untick any you
  want to leave out.
- **What does not**: painting, selections, layer commands and the Image
  menu's changes. They are listed greyed out, since they belong to this
  image's own pixels or layout. A step that changed nothing on this image
  left no history entry, so it is not listed either; use Record Macro to
  capture a sequence exactly as you performed it. Steps you have undone are
  not listed. When the undo history has reached its size limit and dropped
  its oldest steps, a note above the list says "Earlier edits discarded":
  those steps are gone and cannot be transferred.
- **Where to**: selected images (offered when two or more images other than
  this one are selected), every other open image, one group, or one other
  image. The
  image the steps came from is never changed, even when it belongs to the
  chosen group.
- **Apply** adds one undo entry on each image it ran on, named
  `Transfer from "<image>"`, so one `Ctrl+Z` takes it back there, and
  **Edit > Undo Across Images** takes it back on every image at once. An image a
  step cannot run on is left as it was and named in the summary, as with a
  macro run. The dialog stays open, so you can send the same steps somewhere
  else.
- **Save as Macro...** saves the checked steps as a new macro instead.

A step that ran inside a selection is marked so. On another image it applies
inside that image's own selection, or to the whole layer if it has none.
Selection steps themselves do not transfer, so transferring a macro run's
"Select by Colour, Hue / Saturation" (or saving it as a macro from here)
keeps only the Hue / Saturation, which then recolours the whole layer of an
image with nothing selected. Run the macro itself on those images instead.
Values are carried exactly as they were applied, so the palette note below
applies here too.

Layer navigation has no history item, so transferring a macro's edits or
saving those edits as a macro drops its layer moves. "Select Top Layer,
Invert" transfers as Invert on the target's active layer. Use Record Macro
to keep the layer moves.

## Palette indices, not colours

A value that picks a palette entry (an outline index, say) is recorded as
the entry's number, not its colour. Run on an image with a different
palette, it uses whatever colour that image has at the same number. That is
usually what an indexed workflow wants, but check the result when the
palettes differ.

## Where macros are kept

One `.json` file per macro, in a `macros` folder under daubED's data folder:
`~/.local/share/daubED/macros` on Linux (or `daubED/macros` under
`$XDG_DATA_HOME` when that variable is set),
`~/Library/Application Support/daubED/macros` on macOS, and
`%LOCALAPPDATA%\daubED\macros` on Windows. Setting the `DAUBED_MACRO_PATH` environment variable uses another
folder instead. The Macros menu rereads the folder each time it opens, so a
macro file copied in from elsewhere shows up without a restart.
