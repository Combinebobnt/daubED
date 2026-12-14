# Addons

An addon is a file you put in daubED's addons folder that adds a tool or an
operation to the program, or hooks into its window (see Window hooks below). Addons are read once, when daubED starts, so a
new or changed one takes effect on the next launch.

## Where to put them

- **Running from a source checkout:** an `addons` folder beside the
  launcher scripts. daubED does not create it; make it yourself.
- **A standalone bundle:** an `addons` folder in your data directory,
  `~/.local/share/daubED/addons` on Linux (or `daubED/addons` under
  `$XDG_DATA_HOME` when that variable is set),
  `~/Library/Application Support/daubED/addons` on macOS and
  `%LOCALAPPDATA%\daubED\addons` on Windows, since nothing inside the build
  itself is writable. An addon
  here can use numpy, Pillow and daubED's own modules, which is what the
  build ships, and nothing else.

Setting the `DAUBED_ADDON_PATH` environment variable reads addons from that
folder instead of either of these.

An addon is a `.json` file, a `.py` file, or a folder holding an
`__init__.py`. A name starting with `.` or `_` is skipped, so renaming one
to start with `_` parks it without deleting it.

## Asking before running code

A `.py` or folder addon is ordinary Python, and it runs with your full
account privileges: it can read, change and delete anything you can. So the
first time daubED finds one, again whenever its code changes (any `.py`
file, for a folder addon), and again if it moves, it
asks **Run addon?** before running it. Anything but Yes, including closing
the question, leaves it unrun, and you are asked again next launch. The
answer is remembered for that exact content only, so an edited file asks
afresh. Only say yes to a file you put there on purpose.

![The Run addon? question for pixel_tools.py, with No as the default answer](images/10-addons-run-prompt.png)

*No is the default, so pressing Enter or closing the question leaves the
addon unrun.*

A Python addon adds itself by registering a tool with
`daubed.tools.TOOL_REGISTRY` or an operation with
`daubed.ops.OPERATION_REGISTRY`, and must give it a title and a status bar
tip, since there is no menu text for it otherwise. An operation also needs
a `menu` class attribute of `"adjustments"` or `"effects"`, the menu it
appears in; anything else stops the addon loading. An operation can also
set a `category` class attribute to choose its submenu (see Submenus
below); the built-in labels are importable from
`daubed.ops` as `CATEGORY_TONE`, `CATEGORY_EDGES` and so on. It can set an
`icon` attribute too (see Icons below). Each option's `tip=` is what its
dialog's **?** button lists under that option, and what hovering the option
shows, so a Python operation's dialog explains itself with no extra code.

## JSON addons

A `.json` addon is data, not code: nothing in it runs, so it is never asked
about. It describes one colour adjustment, which appears in the Adjustments
menu, or in Effects if its `menu` says `effects`. It needs a `name`, a
`title`, a `status_tip` and a `kind`, which is one of two:

- `lut`: a curve given as `[x, y]` control points, whole numbers from 0 to
  255, joined by straight lines. The points must be in order of `x`, with
  no `x` repeated. Either `points`, used for all three channels, or
  `channels` holding a separate list for each of `r`, `g` and `b` (all
  three are needed).
- `expression`: a formula per channel under `expressions`, computing the
  new `r`, `g` or `b` (each 0 to 255) from the old ones; a channel left out
  keeps its value. Formulas can use `+`, `-`, `*`, `/`, `%`, a leading `-`
  or `+`, comparisons, `not`, `x if test else y`, and `abs` and `round`
  (one argument each) and `min` and `max` (exactly two each); results are
  rounded and clamped to 0 to 255.
  `parameters` can add values the user sets in the operation's dialog. Each
  has a `type`, a `name` (unique, and not `r`, `g` or `b`, which already
  mean the channels) and an optional `label` shown in the dialog, the name
  itself when left out. The type is either a whole number (`int`, with a
  `minimum`, `maximum` and `default`) or a `choice`, whose `choices` list
  holds `[value, label]` pairs and whose optional `default` is a value,
  the first one when left out. A formula reads a choice as a number, so its
  values must be numbers, such as `["2", "Double"]`. A whole number whose
  range spans 4096 or less gets a slider beside its box. Each can also have
  a `tip`, a sentence saying what it does, shown when you hover it and
  listed by the dialog's **?** button.

Either kind changes colour only, one pixel at a time: it never touches
alpha, and cannot read a pixel's neighbours. On an indexed image it
recolours the palette, like most built-in adjustments (see
[Changing the Whole Image](09-changing-the-whole-image.md)).

An optional `category` key chooses the operation's submenu, the same as
the class attribute of that name on a Python operation, and an optional
`icon` key gives its menu row an icon (see Icons below).

## Submenus

Both menus group their operations into submenus, and an addon operation's
`category` names the one it joins. The built-in labels are Alpha, Colour
and Tone under Adjustments, and Animation, Blur and Sharpen, Distort, Edges,
Noise, Render, Stylize and Texture under Effects. A `category` matching one of those, or another
addon's, in any mix of upper and lower case, joins that submenu. A new
label makes a new submenu, sorted in with the rest by name. Leaving
`category` out puts the operation directly in the menu, below the
submenus.

![The Effects menu with a Retro submenu open, holding two addon operations, Phosphor Green and Scanline Fade, each with an icon](images/10-addons-submenu.png)

*Two JSON addons whose `category` is `Retro` make a new submenu, sorted in
by name. Phosphor Green's icon is a PNG it ships; Scanline Fade names
daubED's own `view-grid` (see Icons below).*

## Icons

An addon operation's menu row has no icon unless it asks for one, in
either of two ways:

- **One of daubED's own icons**, by name, such as `layer-add`. The full
  list is `ICON_NAMES` in `daubed/core/icon_names.py`. These follow the
  window theme like every other icon in the program.
- **A PNG the addon ships.** In a `.json` addon, give its path relative
  to the `.json` file, such as `"icon": "icons/mine.png"`; it must stay
  inside that folder. In a Python addon, give `"addon:"` followed by the
  file's absolute path, for example
  `icon = ADDON_ICON_PREFIX + str(Path(__file__).with_name("mine.png"))`,
  with `ADDON_ICON_PREFIX` imported from `daubed.ops`.

The PNG can be at most 256 by 256 pixels and 1 MiB; menus show it at 16
pixels, so a small square image looks best. It keeps its own colours and
does not change with the theme, so pick colours that read on both a light
and a dark menu.

A name daubED does not know, or a PNG that is missing, too large or not a
PNG at all, stops the addon loading, and Help > Diagnostics says why. A PNG
that passes those checks but will not decode leaves the row without an
icon.

## Window hooks

A Python addon that needs the window itself, to show a panel of its own,
follow your edits or open a document, registers a window hook: a
`WindowHook` holding a name and a function, filed with
`daubed.hooks.WINDOW_HOOKS`, both importable from `daubed.hooks`. For
example `WINDOW_HOOKS.register(WindowHook("my_addon", ready))`.

The function, `ready(host)` here, runs once, after the window appears and
before any file named on the command line opens. It is handed a host, which
is everything an addon may use:

- `host.parent_widget`: the main window, to parent a dialog to. Addon
  panels are modeless dialogs, not docks.
- `host.active_document()`: the image on screen, or `None`. **Read it, and
  change it only through `host.put_layer`**: an edit made straight into it
  bypasses Undo, so you could not take it back.
- `host.put_layer(name, pixels)`, with optional keywords `uid`, `below`,
  `above` and `description`: adds a layer called `name`, or replaces the pixels of
  the layer already called that, as one step Undo takes back. `pixels` is a
  numpy `uint8` array the size of the image: palette indices, shape
  `(height, width)`, for an indexed image, or RGBA, shape
  `(height, width, 4)`, otherwise. `uid` picks an open image (the active one
  by default). A new layer goes directly under the layer named by `below`,
  directly over the one named by `above`, or else over the selected layer.
  A replaced layer keeps its place, visibility, opacity and blend mode, and
  the selected layer never changes. `description` is the Edit menu's
  "Undo ..." text. It returns `"added"`, `"replaced"`, or `"unchanged"` when
  the pixels were already the same, which records nothing. A floating
  selection on that image is landed first, even for an `"unchanged"` call.
  It raises `daubed.hooks.LayerWriteRefused` when it cannot write now, with
  `.reason` one of `closed` (no such open image), `busy` (an operation, a
  stroke or a modal dialog is in progress, your own included: close it
  first, then try again; a modeless addon panel is fine), `locked` (that
  layer, or a layer group it sits in, is locked), `ambiguous` (two layers
  share that name) or `no-anchor` (no layer has the `below`/`above` name), and
  its message is a sentence you can show. A wrong array raises `ValueError`
  or `TypeError`, and so does giving both `below` and `above`, or passing a
  layer's own pixel array: hand over a copy (`pixels.copy()`), since editing
  the layer's array in place would leave nothing to compare against. It
  cannot be called from inside a `subscribe` function,
  which would be dropped for it; schedule it from there with
  `QTimer.singleShot(0, ...)` instead.
- `host.active_uid()`: a number that identifies the open image for as long
  as it stays open.
- `host.subscribe(fn)`: calls `fn(event)` whenever something changes, and
  returns a function that stops it. `event.kind` is `content` (the image
  changed: a stroke, an operation, a layer change, undo or redo), `switched`
  (another image became the active one, including the first one opened) or
  `closed` (the image with `event.uid` was closed). Choosing a tool sends
  nothing. Saving can occasionally send a `content` event with no visible
  change, so treat one as "look again", not as proof something was drawn.
- `host.open_path(path)`: opens a file as a new image, and says whether it
  worked, without any error box.
- `host.open_document(document)`: opens an image the addon built, untitled,
  and returns its uid. An image that is already open is refused.
- `host.add_menu_action(name, title, status_tip, callback)`: adds a row to
  an **Addons** menu, which appears only once a row exists. Each row can be
  given a key in Preferences like any other command; `name` keeps that key
  when the title changes. A `name` any Addons row already has, from this addon or another, raises
  `ValueError`. It returns the row's `QAction`, to grey it out or tick it.
- `host.name`: the name your hook was registered under.
- `host.add_help_button(dialog, button_box, entries, *, summary="")`: gives a
  dialog of your own the **?** button the built-in dialogs have. `entries`
  is a list of `(label, text)` pairs, one per control, in the order the
  dialog shows them; the button goes into `button_box` (the dialog's
  `QDialogButtonBox`) and opens a popup titled with the dialog's title,
  `summary` first when given. Text shows exactly as written, never as
  markup. An empty label or text raises `ValueError` there and then. For
  example `host.add_help_button(dialog, buttons, [("Frames", "Frames to convert.")])`.

A hook, a subscriber or a menu row that raises an error never stops what you
were doing: the error goes to Help > Session Log and Help > Diagnostics, and
a subscriber that raised is not called again until daubED restarts.

## When an addon misbehaves

Start daubED with `--no-addons`, or with the `DAUBED_NO_ADDONS` environment
variable set to `1`, to skip every addon. That is the way back in if one
stops the program starting, and the first thing to try before reporting a
problem. It turns off scripts too (see [Scripts](11-scripts.md)).

**Help > Diagnostics** lists every addon daubED found and whether it was
loaded, declined or failed, with the reason for a failure. An addon that
fails is removed completely, so nothing half-loaded is left in the menus.
