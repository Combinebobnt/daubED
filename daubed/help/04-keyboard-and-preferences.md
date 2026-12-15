# Keyboard and Preferences

## Every key is rebindable

Every command that can take a key - every tool, every saved
[macro](08-macros.md) and most menu items - is bound
through one table, and every entry in it can be changed. Menu items that only
show, hide or open something (Open Recent, the panel toggles) take no key, and
the arrow-key nudge and Escape are fixed. So are the editing keys while you
type with the [Text tool](02-tools.md#a-tool-that-stays-live): letters,
Return, the arrows, Home and End, Backspace and Delete, and the
system's own select-all, copy, cut and paste keys go into the text rather
than to the commands bound to them. Place Text (Ctrl+Return) is an ordinary
command and can be rebound.

- **Help > Keyboard Shortcuts** shows the keys every command is *currently*
  on, including the effect of any rebind you have made and which tools are
  sharing a key (see [Tools](02-tools.md#why-some-tools-share-a-key) for
  what sharing a key means).
  It has a filter box: type part of a command's name, its section or one of
  its keys to narrow the list (`Unbound` finds the commands with no key).
  A menu choice whose name only makes sense under its submenu is listed
  with the submenu's name in front: View > Tiling's Horizontal is `Tiling: Horizontal` here
  and in Preferences > Keybinds.
- **Preferences > Keybinds** is where keys are actually changed. Each command
  has a primary and a secondary key; either may be cleared independently.
  Click a key field and press the new combination; `Default` restores both
  keys for that row, and there is a reset-all button for the whole table.
  The filter box above the rows narrows them the same way the Keyboard
  Shortcuts window's does, and empties each time Preferences opens; the
  reset-all button still covers the rows it hides. Rebinding
  is refused if it would collide with another command (tools that share a
  key on purpose excepted) - Qt does
  not fire either action when two share a sequence, silently, so this
  program will not let you create that state by accident.
- The same tab's **Mouse wheel** section sets what the wheel does on the
  canvas: plain, with `Ctrl`, with `Shift` and with `Alt`, each one of
  Scroll vertically, Zoom, Scroll horizontally or Adjust tool size. The
  defaults are scroll vertically, zoom, scroll horizontally and adjust tool
  size, in that order. Each row has its own `Default`, and the reset-all
  button covers these rows too. Any other combination, such as `Ctrl` +
  `Alt` + wheel, scrolls vertically.
- Under it, the **Drawing modifiers** section sets the **Constrain** key:
  `Shift` (the default), `Ctrl` or `Alt`. Held while dragging, it squares a
  shape or a Select or Ellipse box, snaps a line to 15-degree steps and a
  gradient to 45, keeps a resize's proportions and snaps a rotation. It works
  pressed or let go partway through a drag, even with the pointer held still.
  The key keeps its other roles too: as `Ctrl` it also adds to a selection,
  and pressing a line node with it held deletes that node; as `Alt` it also
  subtracts from a selection and moves a curve handle alone. The row has its
  own `Default`, and the reset-all button covers it.
- Adjust tool size moves the active tool's size by one per notch, up for
  larger, and stops at the size's limits. It does nothing on a tool with no
  size or whose size is greyed out (the Pencil's, which is fixed at 1 px), nor while an operation is running. Mid-stroke a notch is ignored, as the
  tool size keys below are: the stroke keeps the size it started with. The
  change lasts for this session, the same as those keys. A notch it cannot
  use is not passed on to scroll the view instead, even at the smallest or
  largest size.

![The Keybinds tab of Preferences filtered to "zoom", showing the Ctrl wheel row and the Zoom In, Zoom Out and Zoom To rows](images/04-keyboard-preferences.png)

*Preferences > Keybinds with "zoom" typed in the filter box: only the
matching rows stay, the wheel's Zoom row among them. Zoom To has no key
until you give it one.*

A rebind you make here takes effect immediately and is remembered between
sessions; the Keyboard Shortcuts window updates itself the moment you make
one, if it is open.

Two alternatives are shown with "or", not a comma (commas separate the
strokes of one key sequence). Commit and Deselect defaults to Return or
keypad Enter; while you type text, Return starts a new line and Place Text,
Ctrl+Return, lands it. If a saved binding collides with a new shipped default, the
saved binding wins. Other clashes are left off at startup and reported in
the status bar and session log, without deleting the saved choice. A
shipped key left off this way comes back in the same session once nothing
else holds it, for instance when the macro that had it is deleted or the
other binding is moved, and the session log says so.

### Tool size keys

**Decrease Tool Size** (`[`) and **Increase Tool Size** (`]`), in the Tools
section of both lists, change the active tool's size by one (see
[Tools](02-tools.md#size-and-tip) for which size each tool has). **Decrease Tool Size by
Step** (`Ctrl+[`) and **Increase Tool Size by Step** (`Ctrl+]`) change it by
the **Large tool size step** on the Tools tab in Preferences, 5 unless you
change it. All four are ordinary commands, so they can be rebound like any
other.

- A text field, a number box in the tool options and a key field in
  Preferences keep a bare bracket for typing, so click the canvas first to
  use `[` or `]` after editing one.
- While you hold the mouse button down mid-stroke, the keys are ignored,
  and nothing is saved up for when you let go: the stroke keeps the size it
  started with. The next key after the release works as normal.
- A change made with these keys lasts for this session, the same as typing
  into the Size box: the tool keeps it when you switch tools or images, and
  the next start goes back to the tool's default. To make the new size the
  default, use **Load From Toolbar** on the Tools tab in Preferences, which
  saves all of the active tool's current options as its defaults.

## Finding a command

**Help > Find Command...** (`Ctrl+Shift+P`) opens a search box over the window.
Type part of a command's name and the list narrows to the commands that
match, best first; `Enter` runs the highlighted one exactly as its menu item
would, `Up` and `Down` move, and `Esc` closes. It searches every menu
command, effect and adjustment, every tool, your saved macros, scripts and
recipes, and the View > Panels toggles.

You need not spell a name out: `brmap` finds Make Brightmap, and a few
commands also answer to other words (`glow` finds Make Brightmap, `scale`
finds Resize Image). Colour and color, grey and gray, centre and center are
treated as the same word. A key works too: typing `ctrl+l` finds the command
on that key.

Each row shows where the command lives in the menus and its key, so the box
also teaches you where to find a command next time. A command that cannot
run right now is still listed, greyed, with the reason under its name;
pressing `Enter` on it shows the reason again rather than running anything.
With nothing typed, the commands you last ran from here come first.

![Find Command with "glow" typed: Glow greyed with the reason it cannot run, and Make Brightmap found through the word glow](images/04-keyboard-command-palette.png)

*Find Command with `glow` typed on an indexed sprite. Each row names its
menu on the right; a greyed row says why it cannot run.*

## Preferences

Opened from the Edit menu (or wherever your platform puts application
preferences).

- **General** - how documents start, open and close. New images: the size
  and background, and whether File > New skips its dialog (see
  [New in one click](#new-in-one-click)).
  Opening and closing: whether opening a file that is already open switches
  to it rather than opening a second copy, whether opening an indexed file
  converts it to truecolour on the way in (see
  [Indexed Images and Palettes](03-indexed-images-and-palettes.md)), and
  under it, whether that also applies to an indexed `.daub` file: off, the
  default, a `.daub` file opens in the mode it was saved in; on, it opens in
  truecolour too and its next save stores colours rather than palette
  indices. The sub-option is greyed while the one above it is off. Then
  what happens to an image tagged with a colour profile other than sRGB
  (see [Colour profiles](07-files-and-formats.md#colour-profiles)): keep
  its colours as stored, the default, or convert a truecolour image to sRGB
  as it opens or is imported. A converted image opens with nothing to undo,
  so to get its stored colours back, set this to keep and open the file
  again; a converted import goes with the import's own Undo. Indexed
  images, including one opened in truecolour, and `.daub` documents are
  never converted on open.
  Then how many files File > Open Recent lists, 10 by default, up to 30;
  0 turns the list off without forgetting it.
  Also which palette index a Doom
  picture's transparent gaps open as (247 unless you change it), and whether
  closing a document with unsaved changes asks first. Colours: the default
  drawing colours. Adjustments: which way Levels' Gamma box is numbered,
  above 1 darkening as in Paint.NET (the default) or brightening as in
  Photoshop and GIMP; presets and macros make the same change either way,
  and step lists always show the Paint.NET number. Settings file: export
  and import (see
  [Exporting and importing settings](#exporting-and-importing-settings)).
- **Appearance** - the size of the Tools dock's icons (at Large, a window
  of the default size with an image open has too little height for every
  tool, so the Tools dock scrolls; Medium shows them all), the document
  strip's thumbnails and the Layers panel's layer thumbnails (64px unless
  you change it, or Off); how many rows of favourite colours the Colour dock shows
  before it scrolls (2 unless you change it, up to 8, or drag the bar above
  them; a cramped dock may show fewer) and how many swatches each row holds
  (16 unless you change it, or Auto to fit the width); the status bar's
  colour readout, where hue is in degrees, saturation and value are in
  percent and alpha stays 0-255 in both; and HiDPI handling, which is not
  available yet.
- **Theme** - how the window is coloured. The theme picker is a grid of
  swatches, one row per colour family, lightest on the left: the neutral
  greys (Light to Charcoal, all neutral but Dim's slight blue), then blue,
  green, teal, orange, rose and violet, each from Pale through Light, Mid
  and Dim to Dark. The blue themes once called Frost, Mist, Slate and Steel
  are now Pale, Light, Mid and Dim blue. The Special row holds System,
  which follows the desktop, Haze (halfway between Silver and Light blue),
  two high-contrast themes, two Solarized ones and daubED, the program's
  own near-black orange theme that its icon shares; your own themes have a
  Custom row. Hover a swatch for its full name. Every theme keeps the area
  around the image neutral. The buttons above the grid create, edit, import,
  export and remove themes (see [Theme files](#theme-files)).
- **Canvas** - how the image looks on screen. Zoom: what zoom a newly-opened
  document starts at (Fit to Window, the default, or Actual Size), and how
  pixels are drawn at a zoom step that does not land on whole screen pixels.
  Auto, the default, smooths below 100% and at 125%, 150%, 175%, 250% and
  350%, and stays sharp elsewhere; Nearest keeps every step sharp, at the
  cost of an uneven pixel grid at those steps; Smooth resamples every step.
  Pointer: whether tools with a Size outline the pixels one dab would cover,
  and the Picker the one pixel it samples (on by default, with a crosshair
  pointer), and whether the pointer over the image shows the active tool's
  icon beside a small crosshair that marks the exact pixel (on by default; a
  handle the tool can drag still shows its own pointer). Selection: the tint
  a selected area is drawn with. Onion skin, for Frame View: how many frames
  it shows on each side (one unless you change it), how faint the nearest
  one is, whether earlier and later frames are tinted, and whether it wraps
  around at the ends.
- **Tools** - each tool's own option defaults - the values a tool starts
  with the first time you pick it in a session, before you have changed
  anything yourself. Also the tool selected at startup, whether the Tools
  panel shows the optional Pan and Zoom tools (off by default, with no default keys;
  see [Tools](02-tools.md#pan-and-zoom)), the large tool
  size step, and what the Constrain key keeps when resizing a selection or a moved piece
  by a handle: its original proportions (the default) or its current ones
  (see [Selections and Moving](05-selections-and-moving.md)).
- **Keybinds** - the full rebinding table, the mouse wheel bindings and the
  Constrain key described under [Every key is rebindable](#every-key-is-rebindable).

Every preference here is applied live: closing the dialog is not what
makes a change take effect.

## Reset All to Defaults

The Tools and Keybinds tabs each have a **Reset All to Defaults** button.
Each discards a whole page of settings at once and cannot be undone, so it
asks first. Cancel, Escape or closing the question changes nothing, and
pressing Return on it cancels too: only **Reset** goes ahead, and it asks
every time, even when nothing has been changed.

- **Tools** resets every available tool's option defaults, the shared
  selection mode, the startup tool, the large tool size step and what the
  Constrain key keeps on a resize handle. A tool you
  have already used this session takes its shipped options straight away,
  the tool you are on stays selected, and the startup tool takes effect at
  the next start.
- **Keybinds** resets both keyboard shortcuts of every available command
  (tools, menu items, macros, scripts and addons) and all four mouse wheel
  rows. A command with no shipped shortcut becomes unbound.

"Available" means loaded in this session: what is kept for a macro or addon
that is not loaded at the moment is left as it is. Neither button touches
the other tab or any other preference, and neither deletes a macro, script,
addon or theme. A single row's `Default`, or clearing one key, still applies
at once without asking.

## Theme files

**New Theme**, on the Theme tab, opens the theme editor on the colours on
screen, whichever theme is active: under System that is a snapshot of your
desktop. Each colour has a button that opens the colour picker and a box
taking `#rrggbb`, and the preview beside them shows a window and the area
around the image in the colours as you change them. Text that would be hard
to read is listed under the preview. Nothing changes in the program until
**Save**, which adds the theme to the Custom row and switches to it;
Cancel leaves everything as it was. **Edit Theme** opens the active theme
the same way. An imported theme is changed in place: saving under its own
name replaces it, and saving under a new name keeps the old one. A built-in
theme opens as a copy, which Save adds to the Custom row, leaving the
built-in as it was. Saving under any name asks before replacing another
imported theme of that name. Right-clicking a theme in the grid (or pressing
the Menu key on it) switches to it and offers Edit Theme, Export Theme and,
for an imported theme, Remove Theme.

![The theme editor with a colour button and hex box per window colour, beside a live preview](images/04-keyboard-theme-editor.png)

*The theme editor seeded from the Light theme: each row's button opens the
colour picker, and the preview on the right follows every change.*

To share a theme, Export Theme writes the colours on screen to a small JSON
file, and Import Theme on another computer adds it to the Custom row. Before
it does, it says what the file will replace, what was missing and filled in, what it could not use and any text that would be hard to
read. A theme file can also be changed in a text editor.

Starting from an export is easiest. Of the colours, only `window` is required:
any other left out comes from Dark if white reads better on that colour than
black does, and from Light if not. Colours are `#rrggbb`. Bevels, disabled text and the like are always worked
out from the others, so an exported Light or Dark comes back close rather
than identical. A theme carries colours only, no font or icon size, and the
selection tint stays your own preference.

An imported theme is one `.json` file in a `themes` folder under daubED's data
folder: `~/.local/share/daubED/themes` on Linux,
`~/Library/Application Support/daubED/themes` on macOS, and
`%LOCALAPPDATA%\daubED\themes` on Windows. Setting the `DAUBED_THEME_PATH`
environment variable uses another folder instead. daubED reads the folder at
startup, so a change made there by hand shows at the next start, and what it
could not use is in Help > Diagnostics. Importing a name again replaces that
theme, and one matching a built-in gets `(imported)` added. Remove Theme
deletes the active imported theme's file.

Nothing stops a theme from being unreadable, though the import warns you. If
one hides the dialog you need, the theme grid still works from the keyboard
(Tab to it, then the arrow keys), and deleting its file from that folder puts
daubED back on System at the next start.

## Exporting and importing settings

The **Settings file** section at the bottom of the General tab moves your
setup to another computer or a fresh install, or shares part of it.
**Export Settings** writes one `.daubed-settings.json` file holding only
what you have changed from the shipped defaults, in four sections:

- **Preferences** - everything on the General, Appearance, Theme and Canvas tabs,
  the View menu's Toolbar Labels, Rulers, Ruler Steps, Aspect-Corrected
  View, Pixel Aspect and Wrap Tool Options, and the palette's default order. An
  imported theme in use travels inside the file; a built-in one travels as
  its name.
- **Tool defaults** - every tool's option defaults, the shared selection
  mode, the startup tool, whether Pan and Zoom are shown, the large tool
  size step and what the Constrain key keeps on a resize handle.
- **Key and wheel bindings** - every shortcut you changed, the four
  mouse wheel rows and the Constrain key.
- **Favourite colours** - the favourites strip.

What does not travel, and why:

- Window size, position and dock layout: they fit this screen.
- Recent files, document groups and the Reference panel's pictures: they
  are paths on this disk.
- The commands you last ran from Find Command: a usage history, like the
  recent files.
- Which addons and scripts you agreed to run: a file must never approve
  code to run on another computer.
- The last answers given to the New Image, Sprite Sheet, Pack into Sheet,
  Make Brightmap, Save Batch As and Tiling dialogs,
  the Palette Preview dock's state and which Sprite Check rules are ticked:
  they are remembered between sessions, not chosen.
- HiDPI scaling, which is not available yet.
- Macros, scripts, addons, presets and themes other than the active one:
  each is a folder of files (see below), which you can copy as it is.

**Import Settings** reads a file and shows what it would change before
anything changes, with a box for each section the file holds. A ticked
section replaces yours: each setting in the file takes its value, and each
one the file leaves out goes back to its default, so a file that holds a
section with nothing in it resets that section. An unticked section, or one
the file does not hold, is left as it is. A section with nothing to change,
or one that cannot be imported (two commands would end up sharing a key),
is shown greyed. Cancel, Escape or closing the summary changes nothing.

Every value is checked. A setting this version does not know and a value out
of range are listed under Skipped, a key another command already holds is
listed under its section, and each is left out while the rest still imports. A key binding for a macro, script or addon that is not
installed here, and a tool default for a tool that is not, is kept for when
it is, and kept again if the file does not name it. A file that is not a
settings file at all, or is from a newer version that changed its format, is
refused whole.

Before an import changes anything, daubED saves your current settings to a
backup in a `settings-backups` folder under its data folder:
`~/.local/share/daubED/settings-backups` on Linux,
`~/Library/Application Support/daubED/settings-backups` on macOS, and
`%LOCALAPPDATA%\daubED\settings-backups` on Windows, or the folder the
`DAUBED_SETTINGS_BACKUP_PATH` environment variable names. The newest five are
kept. Importing a backup, named in the status bar afterwards and in
Help > Diagnostics, puts back your preferences and favourites, and the tool
defaults and key bindings of the tools and commands installed here. It does
not take everything back: a binding or tool default the import kept for
something not installed here stays, and a theme the import added stays in
the Custom row. When an import replaced an imported theme of the same name, the
old theme file is copied beside the backup too: Import Theme on that copy
brings it back.

The other folders, all under the same data folder and each with its own
environment variable: `macros` (`DAUBED_MACRO_PATH`), `scripts`
(`DAUBED_SCRIPT_PATH`), `presets` (`DAUBED_PRESET_PATH`), `themes`
(`DAUBED_THEME_PATH`) and, in a standalone bundle, `addons`
(`DAUBED_ADDON_PATH`; a source checkout keeps them beside the launcher).

## New in one click

The New Image dialog remembers the last answer you gave it: size, whether
to fill with white, and truecolour or indexed. That answer is kept apart
from the new-image size and background on the General tab, which stay what
you set there. With **Skip the File > New dialog and reuse the last
answer** ticked (off by default), New makes the image straight away from
that last answer. The dialog still opens when:

- the last answer was an indexed image, since the palette has to be chosen
  each time; it opens set to Indexed at the last size and fill;
- it has never been answered yet, in which case it opens on the General
  tab's size and background as usual.

Untick the box to get the dialog back every time.

**Open the File > New dialog on the last answer** (off by default, just
below) keeps the dialog but fills it in from that last answer instead of the
General tab's size and background, which it still uses until there is a
last answer. With both boxes ticked, Skip wins, except for an indexed last
answer, where the dialog opens filled in as above.
