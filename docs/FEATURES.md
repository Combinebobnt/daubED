# daubED features

The main features in more detail, grouped by area. `README.md` has the
short version, and `CHANGELOG.md` is the full inventory.

## The document and the window

- The **document model** (palette, layers, flatten, geometry) with indices
  treated as authoritative in indexed documents rather than reconstructed from
  RGB.
- A **canvas**: open a PNG, zoom from 1/32 to 64x, pan, and a pixel grid past a
  threshold, for sprite work at 400–800%.
- The **window around it**: the full menu bar, a toolbar, a tool-options
  strip, a status bar, and Tools, Palette, Colours, History and Layers panels
  that dock, float and remember where you left them. Menus and tools for
  features that do not exist yet are present but greyed, with the reason in the
  status bar; nothing enabled anywhere claims to do something this build
  cannot.
- **Undo/redo** over everything that edits a document, in three tiers: a
  zero-storage one for field and palette edits, a structural one for the layer
  stack, and whole-layer snapshots for pixels. Capped at 512 MiB and 500
  items, and it knows whether what is in memory matches what is on disk.
- A **History panel** you can click back into, and a **Colours panel** with RGB,
  HSV and alpha sliders plus a held second colour to swap to. Its **Wheel**
  button shows a **Colour Wheel panel** that changes the drawing colour as
  you drag and leaves the keyboard with the canvas. Recolouring a palette
  entry uses a picker dialog with a wheel, exact RGB, HSV, alpha and
  `RRGGBBAA` hex entry, and Recent, Defaults and Favourites swatch grids, the
  same dialog on every platform.
- **New, Open, Save and Save As.** New asks for a size and colour mode; an
  indexed image needs a palette, taken from a file or copied from another
  open indexed image. Saves are atomic: a crash mid-save leaves the file
  that was already there untouched. Nothing discards unsaved work without
  asking first, including closing the window.
- **More than one document open at once**, in a thumbnail strip above the
  canvas: click a thumbnail or `Ctrl+Tab` to switch, drag one to reorder,
  and right-click for a menu covering that image (save, close, copy its
  path, open its folder) or its group. Documents can be grouped, a group
  can be collapsed to one chip or closed as a unit, and the active
  thumbnail's border is highlighted.
  Ctrl/Shift-click selects several images, then an adjustment, effect or
  saved macro can run on them with one set of values after a confirmation.
  Undo remains per image.
- **Crash handling.** An error daubED cannot handle writes a crash report
  (traceback, version, system details, and the session's own log) to a
  local text file and shows it in a dialog; nothing is sent anywhere. A
  crash too hard to show anything for is picked up and shown the next time
  the program starts instead.

## Drawing tools

- A **pencil**, on indexed and truecolour documents alike, taking its colour
  from the palette grid on an indexed image and from the Colours panel on a
  truecolour one. Always one pixel wide, for quick single-pixel lines without
  changing the Brush's settings. Spacing stays adjustable in the options strip;
  use Brush for larger strokes.
- A **brush** beside it, with an adjustable hardness. On a truecolour image the
  edge fades; on an indexed one it becomes an ordered stipple of the same index
  instead, because a fade there would need colours the palette does not have and
  inventing them is the one thing this program will not do. The stipple is a
  named option rather than a hidden fallback, so it can be chosen on a
  truecolour image too. On a truecolour image its Blend option paints with any
  of the layer blend modes, Multiply to glaze a shadow or Screen to lift a
  highlight.
- An **eraser**, the Brush's shape taking alpha out instead of painting colour
  in. A truecolour image keeps the colour under a partial erase, since only
  alpha moves; an indexed one writes the palette's transparent index, and
  greys out with a reason if the palette does not have one. Strength caps how
  much one stroke can take out, so a soft erase does not vanish in one pass.
- A **flood fill**, contiguous on an ordinary click (Shift+click fills every
  matching pixel instead) and clipped to the selection. Fully transparent
  pixels all count as the same colour, which matters on real indexed
  files: a palette can carry two different fully-transparent indices,
  and a fill that stopped between them would stop at a boundary nobody can
  see.
- A **recolour brush**: a dab that replaces one colour with the
  drawing colour and leaves every other pixel alone. The colour replaced is
  the one under the first click, or the secondary colour. At its default
  tolerance of 0 % it matches indices rather than colours on an indexed image,
  so two palette entries that look the same stay two different colours; above
  0 % it compares colours, and still paints only the drawing colour over what
  matched. It can recolour every match it passes over
  or only the patch first clicked in, and on a truecolour image its edge can
  be softened like the Brush's.
- **Shapes**, from rectangles and ellipses to stars, arrows and a heart,
  picked by icon and dragged out as an outline, a solid fill, or
  both at once with the outline in one colour and the fill in the other. A
  shape stays live after you let go, so its options and colours can still
  change until Enter or Finish lands it. Edges are hard by default; Shift
  keeps the drag box square.
- **Line/Curve**, **Gradient** and **Text** tools: paths with straight,
  Bezier or spline nodes and end caps; a gradient in five shapes; text typed
  on the canvas, wrapped in a frame and styled with outline, shadow, glow
  and gradient fill. Like a shape, each stays editable until landed.
- A **colour picker**, sampling the active layer into the palette grid on an
  indexed image and into the Colours panel on a truecolour one.
- A **clone stamp**: Ctrl+click to set a source, then paint to copy the layer
  from there at the same offset, which every later stroke keeps until the next
  Ctrl+click. A stroke copies the pixels as they were when it started, so
  dragging across its own output does not smear it. Its edge can be softened
  like the Brush's.
- A **smudge** tool, pulling the colours under the brush along the stroke; on
  an indexed image it dithers between indices already present.
- An **effect brush**, painting an adjustment or effect on under the stroke
  at that operation's current settings.
- A **smart fill brush**: paint over a spot and on release it is filled
  with patches copied from around it.
- **Liquify**, a brush that pushes, twirls, puckers and bloats the pixels
  already there. Its strokes build up one warp of the original and land as
  one undo step; an indexed image keeps its own colours.
- **Spray** (`A`), an airbrush that builds density while the button is held
  still.
- **Mirror painting** (`View > Mirror`): what you paint is repeated across a
  horizontal or vertical mirror line, or into all four corners with both on.
  The lines can be moved, and each open image keeps its own.

## Selecting and moving

- **Four selection tools** (rectangle, ellipse, lasso and magic wand),
  with marching ants, Select All and Deselect, and Escape to clear. Every tool
  that writes pixels is clipped to the selection, and a selection is undoable
  like any other edit. A rectangle is stored as a rectangle rather than as a
  mask, so the commonest case costs the undo stack nothing. Zoom in and drag
  inside one pixel to select it; a plain click still clears the selection.
- **Moving pixels, and moving the outline over them.** Move Selection lifts
  the pixels under the outline; Move Selection Bounds moves the outline while
  the pixels stay put. Both drag, resize and rotate through the same handle
  frame. A truecolour piece can be resampled with any of the six Resize
  Image modes; an indexed one with Nearest Neighbor or RotSprite, the two
  that only copy existing pixels and so are correct on a palette index.
- **Cut, copy and paste**, holding the pixels in the document's own kind:
  an indexed copy carries indices and the palette they mean something in, so
  a copy and paste inside one document is exact. Going through RGBA and
  quantising back is this program's founding rule in reverse, and can punch
  holes through a sprite. A paste arrives as a floating piece the Move tool
  is already holding, which is the same object a Cut leaves behind.

## Image, adjustments and effects

- **Whole-image geometry**: Crop to Selection, Auto-Crop, Resize
  Image, Canvas Size, Offset (a wrapped slide, for working a tiling
  texture's seam), Flip Horizontal/Vertical, and Rotate 90 clockwise, 90
  anticlockwise or 180, each on every layer at once. Resize Image offers
  Nearest Neighbor, Bilinear, Bicubic, Lanczos, Supersampling and RotSprite
  (pixel-art smoothing) on truecolour; an indexed image can use Nearest
  Neighbor or RotSprite.
- **Colour adjustments and effects.** Adjustments (a per-pixel colour
  function: Brightness/Contrast, Curves, Levels, Auto Level, Auto Level and Midtones, Auto Contrast, Posterize, Invert, Hue/Saturation,
  Color Balance, Colorize, Tint, Sepia, Greyscale, Gradient Map, Metallize,
  Set All Alpha to Max, Alpha Threshold,
  Colour to Transparency, Remove Background) and Effects
  (spatial or generative: Add Noise, Anti-alias, Blur, Clouds, Drop Shadow,
  Emboss, Bevel, Glow, Morphology, Outline, Pixelate, Sharpen, Smart Fill, Bleed
  Edges, Feather Alpha, Make Seamless, palette Quantize, and across an
  animation's frames Gradient Map per Frame, Hue Shift per Frame and Frame
  Jitter) are separate menus over the same underlying operation registry, on
  both the menu bar and, where they apply to a palette, Recolour Entries.
- **Bevel** (`Effects > Stylize > Bevel...`) lights a band inside a layer or
  selection edge. Truecolour uses highlight and shadow tints; indexed uses
  a palette ramp you can save as a preset. Neither changes transparency.
- **Curves** (`Adjustments > Tone > Curves...`, `Ctrl+Shift+M`): a tone curve you
  draw, in five channel sets (RGB, Luminosity, HSV, CMYK and Alpha), with
  straight or smooth interpolation and a live preview on the canvas. The
  smooth interpolation is monotone, so the curve never overshoots a control
  point and flattens against the top or bottom of the range. Alpha mode is
  truecolour only, since an indexed palette's alpha column is its
  transparency chunk.
- **Recolour Wizard** (`Adjustments > Colour > Recolour Wizard...`): chains
  adjustments per colour range into a saved recipe. It can fit a range to a
  colour group picked from the image, list
  the groups an image holds, and set a region up from a described result
  ("the dark reds change colour to blue").
- **Macros**: record a run of adjustments and effects with their values,
  layer navigation, Select All and Deselect, then replay it on the active
  image, selected images, every open image, or a group. Bindable commands
  select the top/bottom layer and first/last image or frame directly.
- **Addons**: a `.py` addon can add a tool or an operation and is asked
  about before it first runs, and again whenever it changes; a `.json`
  addon describes a colour adjustment as a curve or a per-channel formula
  and runs no code at all. `--no-addons` skips them all.
- **Scripts**: Python scripts get a small `daub` API, run from the Scripts
  menu, the Python Console or the command line (`--run-script`, no window).
- **Sprite sheets**: `Image > Slice into Layers...` cuts a sheet into frames,
  by grid or by detection, and frames can be packed back into a sheet.
- **Colour profiles** (`Image > Color Profile...`): shows the image's
  profile, assigns one or converts to sRGB. Profiles are kept on save where
  the format allows.

## View

- **Tiling** (`View > Tiling`: None, Horizontal, Vertical or Both): copies of
  the image along the tiled edges, so a seam that will not tile cleanly is
  visible while you work, and painting that runs off an edge, or lands on a
  copy, continues on the image. **No Overpainting** makes the copies view-only.
- **Frame View** (`View > Animation > Frame View`): one layer on its own, as one frame
  of an animation, hidden frames included. It only changes what the canvas
  shows, never what is saved, and turns on when an animation is opened.
  A frame row in the Layers panel steps through the frames (`,` and `.`),
  edits each frame's delay, and turns on an onion skin of its neighbours.
  `View > Animation > Play Animation` previews the frames in a loop on the canvas.
- **Aspect-Corrected View** (`View > Aspect-Corrected View`) draws pixels at
  the shape an old game's screen gives them, picked under `View > Pixel
  Aspect`: 1.2 times taller (320x200 on 4:3, the default), 1.17 or 1.67
  times wider (256x224 and 160x200 on 4:3), or a custom shape from four
  times taller to four times wider. It changes the display only.
- **Reference panel**: keeps other pictures in view while you draw, picks
  colours from them (the nearest palette entry on an indexed image) and can
  show one under or over the canvas. A reference is never saved with the image.

## Indexed images and sprites

- **Palette entry recolouring** (change what an index looks like and every
  pixel using it follows, with no conversion to truecolour and no reindexing)
  and explicit **convert to truecolour / back**, where the way back is
  exact-match only and refuses rather than guessing.
- A **Sprite Offsets dialog** (`Image > Sprite Offsets...`, `O`) for the
  `grAb` offsets sprites carry, set by clicking or dragging a crosshair
  in its preview or by typing X and Y.
- **Sprite Check** (`Image > Sprite Check...`): a panel listing likely
  mistakes in the active layer (stray pixels, pinholes, semi-transparent
  pixels, and orphan pixels and doubled corners on flat-colour art). It marks
  each on the canvas and fixes the mechanical ones, each Fix or a rule's Fix
  all as one undoable step.
- **Palette files**: Load Palette reads a WAD's PLAYPAL, raw and JASC `.pal`,
  GIMP `.gpl`, Adobe `.act`, Paint.NET `.txt`, a PNG's palette and a Build
  game's `PALETTE.DAT`, and either attaches it or remaps the image onto it,
  with optional dithering.
- **Light Preview and Palette Cycle** show a light level, fog or colour
  cycle without changing a pixel, with COLORMAP, FOGMAP and Boom colormaps
  read from a WAD, pk3 or lump.
- **Apply Colormap and Apply Translation** bake a light level or a ZDoom
  `Translation` into the indices. Neither changes what is transparent.
- **Make Brightmap** (`Image > Make Brightmap...`) builds a GZDoom brightmap
  from the image.

## File formats

- An **own PNG decoder/encoder** for the shapes real indexed and truecolour
  files actually use, verified by round-tripping a generated corpus of a
  couple of thousand PNGs that holds every awkward shape real sprite sets
  were found to carry (`tools/make_corpus.py`, `tools/corpus_roundtrip.py`),
  and Doom lumps against a real Freedoom IWAD. Many editors drop the palette, the bit
  depth and ancillary chunks on save; this one does not.
- A **layered native format**, `.daub`: a zip holding one PNG per layer plus
  a JSON manifest, so every layer stays independently inspectable with an
  unzip and pixel correctness is inherited from the PNG codec rather than
  re-earned. PNG cannot hold a layer stack, so saving one to PNG warns before
  it flattens.
- **BMP**, read and written by its own codec rather than by a general imaging
  library. It reads the whole realistic matrix (12/40/108/124-byte headers,
  1/4/8/16/24/32 bits per pixel, RLE4 and RLE8, both row orders) and writes
  uncompressed, keeping an indexed image at its own depth with its own palette
  length. The usual library alternative cannot write 4-bit BMP at all and pads
  every palette to 256 entries. BMP holds no sprite offsets and no per-index
  transparency, so a save that would lose either says which, by name, before
  writing.
- **TGA and PCX**, each its own hand-rolled codec rather than a general
  imaging library. TGA sits beside BMP: lossless indices, palette and bit
  depth, no sprite offset. PCX is lossless for pixels but not for the
  palette's own length, which the format has no field for.
- **Doom pictures (`.lmp`) and flats (`.flat`)**, read and written by their
  own codec. A lump stores no palette at all, so opening one offers a palette
  to attach (a PLAYPAL), and a palette or a sub-8-bit depth is outside the
  format rather than dropped by it. A picture's sprite offsets live in its
  own header and survive; its gaps open as a reserved transparent index (247
  unless Preferences says otherwise). A flat has no transparency and must be
  one of the sizes Doom uses.
- **TIFF (`.tif`, `.tiff`)**, read through Pillow and written by its own
  codec. Reading covers what real tools produce (LZW, PackBits, Deflate,
  tiled or stripped, either byte order, BigTIFF, 16-bit grayscale, CMYK), first
  page only, with a warning when anything was converted or dropped. Writing is
  one narrow shape: a single Deflate page, indexed at 1, 4 or 8 bits or RGB or
  RGBA, and saving over a file holding several pages says how many it holds
  first. Pillow cannot write a sub-8-bit palette TIFF without padding it to 256
  entries, which is why the writer is not its. A TIFF `ColorMap` always holds
  exactly 2^bits entries, so a shorter palette comes back padded with black.
  TIFF holds no sprite offsets, no per-index transparency and no resolution.
- **GIF and Animated PNG**, read and written as a sequence of layers, one per
  frame, each with its own delay. The fidelity bar is the rendered frame
  sequence and its timing, not the byte-for-byte stream; GIF additionally
  falls back to truecolour, with a warning, when its frames' palettes cannot
  be merged onto one shared 256-colour table.
- **JPEG and WebP**, both import/export doors rather than round trips: JPEG
  is unconditionally lossy with a 1-100 quality slider defaulting to 95;
  WebP defaults to lossless (bit-exact on a truecolour image) with the same
  slider once Lossy is picked. Neither has an indexed mode, so an indexed
  document loses index identity either way, named by the save dialog.
  WebP is animated as well as still: an animated file opens as one layer per
  frame, and the save dialog's "Save layers as animation frames" checkbox
  (ticked by default for a document with frame delays or a loop count)
  decides whether the layers become frames or flatten. Every frame is
  written whole, so files are larger than a frame-differencing encoder's,
  in exchange for keeping repeated frames and colour under alpha 0.
- **AVIF**, also an import/export door, and always lossy: Pillow's AVIF
  writer has no lossless mode, so even quality 100 can move a colour by a
  step or two. Alpha survives exactly. Saves use JPEG's quality dialog
  (defaulting to 100) and always keep full-resolution colour, since AVIF's
  usual 4:2:0 subsampling smears hard pixel edges. Needs Pillow 11.3 or later.
- **OpenRaster (`.ora`)**, a layer stack like `.daub` but written to be
  opened by other editors (GIMP, Krita) instead of only this one. Every
  layer is an RGBA PNG inside the zip, so it shares JPEG/WebP's index-loss
  gap.
- **DDS, read-only.** Opens a `.dds` texture; never offered as a save
  target. One indexed D3D8-era variant keeps its indices and per-index
  alpha, the rest load truecolour.
- **SVG, read-only and one way.** Opens an `.svg` drawing by rendering it
  once (through resvg) into a single truecolour layer, at a size asked on
  open and prefilled from the drawing's own; the aspect is always kept.
  Command-line, addon and script opens skip the question and use the
  declared size. Never offered as a save target.
- **ICO and CUR**, read and written. Opens a Windows icon or cursor's largest
  image, with a warning naming the sizes not opened. A cursor's hotspot
  becomes the document's sprite offsets. An indexed icon stays indexed when
  its transparency mask marks whole palette colours, and opens as truecolour,
  with a warning, when it does not. Saving writes a single image at the
  document's own size, never downscaled, up to 256x256, and the save dialog
  names the sizes the opened file held that will not be saved. An indexed
  image stays indexed unless its palette has partial alpha (then 32-bit), and
  truecolour is 32-bit. A `.cur` stores the sprite offsets as its hotspot, clamped into the
  image with a warning; an `.ico` drops them, named by the save dialog.
  Fully transparent colours are written black, as Windows needs, with a
  warning when that changes one.
- **Quake MIPTEX (`.mip`)**, a single texture lump, read and written. Only the
  full-size image is kept; saving rebuilds the three smaller mip levels by
  point sampling and takes the texture name from the file name. The lump
  stores no palette, so opening one offers a palette to attach (Quake's
  `palette.lmp`). A fence texture (name beginning with `{`) keeps index 255
  transparent; every other texture is fully opaque.
- **Quake sprites (`.spr`)**, read only. Every frame opens as a layer on one
  canvas aligned on the sprite's origin, which becomes the sprite offsets; a
  sprite that is one frame group opens as an animation with its timing. Like
  MIPTEX, opening one offers a palette to attach, and index 255 is
  transparent.
- **Build Engine tiles (`.art`)**, read only, one tile per open: a picker
  shows every tile in the file by number, and the chosen tile's offsets
  become the sprite offsets. Opening one offers a palette to attach, and
  Load Palette reads a Build game's `PALETTE.DAT` for it.

## Commands and settings

- **Find Command** (`Help > Find Command...`, `Ctrl+Shift+P`): a search box over
  every command, effect, adjustment, tool, macro, script and recipe. A
  command that cannot run right now is listed greyed, with the reason.
- A **settings dialog** (`Edit > Preferences...`, `Ctrl+,`) with a **key
  binding editor**: every command in the program is listed by category and can
  have independent primary and secondary keys, be reset or unbound entirely.
  Bindings are stored as differences
  from the defaults, so a later release changing a default still reaches you.
  Two commands cannot share a key (Qt would make both of them stop working,
  silently), so a clash is refused and names what already holds it. The same
  dialog holds the general preferences: the size and background of a new
  image, whether opening an indexed image converts it to truecolour, and
  whether discarding unsaved changes asks first.
- A **tool-defaults page** in the same dialog, listing every option every tool
  has, plus the mode the selection tools share and which tool the program opens
  on. Each tool opens at its default every session, so a toolbar edit is a
  session change rather than a setting you cannot find later, and "why does my
  brush open at size 15" has a control to point at. `Load From Toolbar`
  promotes the tool you are holding in one click, and like the key bindings,
  only the differences from the shipped defaults are stored.
- **Settings export and import** in the same dialog: preferences, tool
  defaults, key and wheel bindings and favourite colours in one file, to move
  a setup to another machine or share part of it. The import shows what each
  section would change and imports only the ones you tick, checks every
  value rather than guessing, and saves a backup first that undoes it.

What is still missing ships as a greyed menu item rather than an absent one,
naming in the status bar why it is unavailable, rather than pretending
nothing was planned there.
