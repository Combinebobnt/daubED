# Scripts

A script is a Python file you put in daubED's scripts folder. Pick it from
**Macros > Scripts** and it runs once against your open images: it can run
any adjustment or effect with values of its own, write pixels directly, use
the history commands, and open files. Where a macro replays a fixed list of
steps, a script can decide what to do as it goes (loop over every open
image, pick a value from what it finds, skip an image that does not need
it).

## Where to put them

One `.py` file per script, in a `scripts` folder under daubED's data folder:
`~/.local/share/daubED/scripts` on Linux (or `daubED/scripts` under
`$XDG_DATA_HOME` when that variable is set),
`~/Library/Application Support/daubED/scripts` on macOS, and
`%LOCALAPPDATA%\daubED\scripts` on Windows. **Macros > Scripts > Open
Scripts Folder** creates the folder if it is not there yet and opens it.
Setting the `DAUBED_SCRIPT_PATH` environment variable uses another folder
instead.

The Scripts submenu lists every `.py` file directly in the folder by its file
name, and rereads the folder each time it opens, so a new or renamed script
shows up without a restart. A name starting with `.` or `_` is skipped, so
renaming one to start with `_` parks it, and a folder inside it is never a
script.

Each script also has a row in the Scripts section of **Preferences >
Keybinds**, unbound until you give it a key. The key works from the moment
daubED starts, whether or not the submenu has been opened.

## Asking before running code

A script is ordinary Python, and it runs with your full account privileges:
it can read, change and delete anything you can. Nothing about it is
sandboxed. So the first time you run a script, and again whenever its
contents change, daubED asks **Run script?** first. Anything but Yes leaves it
unrun. The answer is remembered for that exact content only, so an edited
script asks afresh, and what runs is always exactly what was there when you
were asked, even if the file changes while the question is up. Only say yes
to a file you put there on purpose.

Starting daubED with `--no-addons`, or with `DAUBED_NO_ADDONS` set to `1`,
turns scripts off along with addons: every script row is greyed out for that
session.

## What a script can use

A script gets one ready-made name, `daub`, and that is the whole supported
way in:

- `daub.document`: the image that was active when the script started. It
  stays that image even after the script opens another one.
- `daub.documents`: every image the script can edit, the ones open at the
  start and then any it opened itself.
- `daub.run_operation(name, document=None, **values)`: runs an adjustment or
  effect by its name, such as `"invert"` or `"brightness_contrast"`, on
  `daub.document` or the image you pass, exactly as the menu would. Values
  out of range are clamped, as a macro's are. An operation that does not
  exist, an option name it does not have, or an image it refuses (Blur on an
  indexed image, say) raises `daub.ScriptError`. It returns whether anything
  changed. A value that is a table of indices, such as Apply Colormap's
  `remap`, goes in as a plain list: pass a numpy row as `row.tolist()`.
- `daub.preset(operation, name)`: the values of a preset you saved in that
  operation's dialog, found by name whatever its capitals, ready to hand on:
  `daub.run_operation("gradient_map", **daub.preset("gradient_map", "Fire"))`.
  It holds what the preset holds, plus anything that follows from it (a
  Metallize material brings its stops), so every other option takes its usual
  value. Gradient Map per Frame reads Gradient Map's presets. An operation
  that does not exist, a name no preset has, or a preset
  file that could not be read raises `daub.ScriptError`, with the reason.
- `daub.edit_pixels(layer=None, document=None)`: used in a `with` block, it
  hands you the layer's pixel array to write into, and records what changed
  when the block ends. `layer` is a layer or its number, and the active layer
  if left out. A locked or hidden layer is refused, and so is one inside a
  locked or hidden layer group, as a paint tool would refuse it. With
  `layer` left out while a layer group is selected in the Layers panel, it
  is refused too: select a layer, or name one. One block cannot open inside
  another.
- `daub.commands`: the history commands daubED's own menus use (adding,
  moving and deleting layers, setting the selection and so on). Each one
  records itself.
- `daub.progress(done, total, note="")`: moves the progress window's bar.
  Call it now and then in a long loop, since it is also where **Cancel** takes
  effect.
- `daub.open_path(path)`: opens a file as a new image and returns it, or
  `None` if it did not open. A file that is already open follows the same
  rule as File > Open (see
  [Files and Formats](07-files-and-formats.md)): a second copy, or the open
  copy if you ticked the preference to switch to it.
- `daub.open_document(document)`: opens an image the script built, untitled,
  and returns it.

Anything a script prints goes to **Help > Session Log**. Only the last 8000
characters of each run's output are kept, after a line saying earlier output
was dropped.

On an indexed image the pixel array holds palette numbers, not colours, so
`pixels[pixels == 3] = 7` repaints every pixel using entry 3 with entry 7.

## One undo per image

Every image a script changed gets one undo entry, named after the script, so
one `Ctrl+Z` takes back the whole run there. The status bar says how many
images changed. **Edit > Undo Across Images** takes a run that changed
several images back on all of them at once.

## When a script fails or is cancelled

If the script raises an error, or you press **Cancel**, every image it
changed goes back to how it was when the script started. Nothing is left
half done. That includes images the script opened itself: they stay open,
put back to how they were when they opened, and the message names them.

After an error, a box says what went wrong, with the details and anything
the script printed behind **Show Details**, and the Session Log keeps the
same. Both keep only the last 8000 characters of what was printed.

A very long script can make so many changes that the oldest fall out of the
undo history, which has a size limit. An image that could then not be taken
all the way back is named in the message, so you know to check it.

## From the command line

A script can also run over files with no window at all:

`.venv/bin/python -m daubed.app --run-script fix.py --output out a.png b.png`

run from the daubED folder (`.venv\Scripts\python.exe` in place of
`.venv/bin/python` on Windows), or the same arguments after the program's
own name in a packaged build. Use that form rather than the launcher
scripts: a launcher runs daubED from its own folder, so relative paths
would point there, and it prints its own messages into the script's output.

The script runs **once per file**. `daub.document` is that file and
`daub.documents` starts with it alone, so a script written for the Scripts
menu works unchanged. A file that fails to open, or whose run raises an
error, fails on its own and the rest still run. With no files given, the
script runs once with no image, for a script that opens its own.

Where the results go:

- `--output DIR` saves each changed image into `DIR` (created if needed)
  under its own name, in its own format. Two input files with the same name
  are refused before anything runs.
- `--in-place` saves each changed image over its own file.
- With neither, nothing is written: the script runs and the report is
  printed, which makes a safe dry run.

Giving both `--output` and `--in-place` is a usage error, and nothing runs.

An image is saved when the script changed it, including a change made
outside `daub.edit_pixels()`, since there is no undo here to protect. A file
the script opened with `daub.open_path` is saved by the same rule, and one
it could not open counts as a failure. An image built with
`daub.open_document` has no file name, so when saving it is reported as not
saved and the run counts as failed. A failed run saves nothing for that
file. When saving, naming one file twice is refused before anything runs.

Other options:

- `--palette PATH` gives files that hold no colours of their own (Doom
  pictures, flats and textures, Quake textures and sprites, Build `.art`
  tiles) their colours (the file's first palette, or a Build
  `PALETTE.DAT`), where the window would ask. Without it they stay on the
  placeholder grey ramp, and the report says so. A Build `.art` file opens
  its first tile with pixels, and the report names which.
- `--transparent-index N` picks the palette entry a Doom picture's
  transparent pixels open as, instead of the usual 247.
- `--accept-losses` saves even when the format cannot hold everything the
  image has, such as a layer stack saved to PNG. Without it that file is not
  saved, and the report says what would have been lost. JPEG and AVIF are
  lossy, so a changed one always needs it, and so does an animation (a GIF
  or Animated PNG with more than one layer), since its layers become frames
  and lose their opacity and blend modes. A format that cannot
  write the image at all always refuses.

What the script prints goes to standard output, so it can be piped. The
report goes to standard error: a line or two per file, saying what the
script did and where the result went. The exit status is 0 when
every file opened, ran and saved; 1 when any of them failed; 2 when the
command itself was wrong and nothing ran; and 130 when interrupted with
`Ctrl+C`, which keeps whatever was already saved.

Naming the script on the command line is your agreement to run it, so
nothing asks first. Only daubED's own adjustments and effects are available
to `daub.run_operation`: addons are not loaded. `--no-addons`, or
`DAUBED_NO_ADDONS` set to `1`, refuses a command-line run too, so with that
variable set permanently, batches will not run.

## The console

**Macros > Scripts > Python Console** opens a window where you type Python
against the open images a line at a time, with the same `daub` as a script.
It is for trying things: look at a layer's pixels, run one adjustment, see
the result, then try the next thing. It opens with or without an image open.
Closing the window ends the session and forgets every variable you made, so
reopening starts fresh.

![The Python Console: four statements run against an open sprite, counting the pixels using entry 89, recolouring them to entry 25, then counting again](images/11-scripts-console.png)

*What you ran and what it showed are in the upper pane; you type in the
lower one.*

Typing works like Python's own prompt:

- **Enter** runs what you typed once it is complete. If it is not (an open
  bracket, or a line ending in `:` that starts a block), Enter starts a new
  line instead, indented to match.
- A block runs when you press Enter on an empty line after it. That goes for
  a one-line block too, such as `for doc in daub.documents: print(doc)`: the
  first Enter starts an empty line, the second runs it. Enter on an empty
  line always runs, so a block left unfinished shows its error.
- **Shift+Enter** always starts a new line, and **Backspace** over
  indentation removes one level at a time.
- A line holding only a comment runs nothing.
- **Up** and **Down** on the first or last line step back through what you
  ran.
- An expression on its own shows its value, as `1 + 1` shows `2`.

Each thing you run gets its own undo entry on every image it changed, named
`Console "..."` after its first line, so **Edit > Undo** takes back one step
of the session at a time. If it raises an error, or you press **Cancel**,
only that step's changes are put back: earlier ones stay, and so do any
variables it set before the error.

`daub.document` is the image that is active when each step starts, so
switching images between steps follows along. `daub.run_operation`,
`daub.edit_pixels`, `daub.progress`, `daub.open_path` and
`daub.open_document` only work while a step is running: a function you saved
that uses one, called later from somewhere else, is refused with an error.
Between steps `daub.document` is `None` and `daub.documents` is empty, so the
console does not keep a closed image in memory. The history commands in
`daub.commands` are not refused that way; one used between steps records an
undo entry of its own, outside any `Console` entry.

A `with daub.edit_pixels()` block has to finish inside the step that opened
it. A generator paused inside one fails its step, and its writes are put
back.

Errors appear in the console itself, never in a box. What a step prints
appears once the step has finished, not as it goes, so for a long loop call
`daub.progress` now and then: that is what shows the progress window, with
its **Cancel**. Nothing asks before typed code runs, since you are typing it,
but it runs with your full privileges just as a script does, and
`--no-addons` greys the console out along with scripts. It also refuses to
run anything while a macro is recording or while another operation is
running. Nothing can be typed in reply to
`input()`, which fails with an error, and `exit()` does not close the console
(it reports `SystemExit`): close the window instead.

A short session on an open indexed image:

1. `layer = daub.document.active_layer`
2. `int((layer.pixels == 3).sum())` shows how many pixels use entry 3.
3. `with daub.edit_pixels() as pixels: pixels[pixels == 3] = 7`, then Enter
   twice since it is a block. Those pixels now use entry 7, and one
   **Edit > Undo** takes back exactly that swap.

## Things to know

- **Change pixels inside `daub.edit_pixels()`.** Writing into a layer's
  pixels anywhere else is a change the history never hears about, so it
  cannot be undone. daubED notices such a change when it is the only thing a
  script did to an image, and says so in the status bar. It cannot notice one
  mixed in with recorded edits on the same image.
- **Don't run an operation or a command inside an `edit_pixels` block.** That
  is refused when the block ends, and the block's writes are put back: the
  operation's own undo entry would otherwise start from pixels the history
  never recorded. Run it before or after the block.
- **`if __name__ == "__main__":` runs nothing.** A script does not run as the
  main program, so code under that line is skipped. Put what the script
  should do at the top level.
- **Opening a file can ask questions of its own.** A Doom picture or flat
  lump stores no colours, so `daub.open_path` on one can stop to ask which
  palette to use, in the middle of the run.
- A script cannot run while a macro is recording, while another operation is
  running, or with no image open.

## A worked example

Save these four lines as `swap-three-for-seven.py` in the scripts folder:

1. `old, new = 3, 7`
2. `count = int((daub.document.active_layer.pixels == old).sum())`
3. `with daub.edit_pixels() as pixels: pixels[pixels == old] = new`
4. `print(f"Swapped {count} pixels from {old} to {new}")`

Open an indexed image, then choose **Macros > Scripts >
swap-three-for-seven** and answer Yes. Every pixel on the active layer
using palette entry 3 now uses entry 7, **Edit > Undo** reads
`Undo Script "swap-three-for-seven"`, and the Session Log has the count.

To do the same to every open image, keep line 1 and drop lines 2 and 4,
since their count is of the active image only. Then turn line 3 into the
indented body of a `for doc in daub.documents:` loop, with
`daub.edit_pixels(document=doc)` in place of `daub.edit_pixels()`. An
adjustment can be run the same way, for example
`daub.run_operation("brightness_contrast", doc, brightness=30)`, which is
one more step inside the same single undo entry.
