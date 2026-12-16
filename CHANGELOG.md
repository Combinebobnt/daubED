# Changelog

Notable user-visible changes, newest first. Versions are numbered
`Major.Minor`; the heading of the newest section is what
`daubed.__version__` must say, which `tests/test_version.py` pins.

## [1.0] - 2026-12-16

The first release.

### Added

- **Indexed images kept exact.** In an indexed document the palette indices
  are the pixels, never colours quantised back on save, so duplicate palette
  colours and several transparent entries survive every edit and save. Convert
  to Truecolour is lossless; Convert to Indexed matches exactly and refuses
  rather than guess, or takes a Nearest colour match with dithering, onto the
  image's own colours, a palette file or another open image. An indexed file
  opened as truecolour still saves back into its own palette.
- **Formats.** PNG through daubED's own codec: bit depth, palette, `tRNS`,
  `grAb` sprite offsets and ancillary chunks round-trip, and a large PNG
  opens in about a second whatever row filters it was saved with. PNGs save
  at zlib's standard compression level, several times faster than its
  smallest for a few percent more bytes. `.daub`, the native
  format (a zip of one PNG per layer and a manifest), keeps layers, groups,
  blend settings, palette and offsets. Also read and written, each within
  the limits its save dialog names: Animated PNG, GIF, BMP, TGA, TIFF, Doom
  pictures (`.lmp`) and flats (`.flat`), and, keeping less, PCX,
  OpenRaster, Quake MIPTEX (`.mip`) and Windows icons and cursors. JPEG,
  WebP (still or animated, lossless by default) and AVIF (always lossy) are
  import and export doors, not round trips. DDS, Quake sprites (`.spr`),
  Build Engine tiles (`.art`) and SVG drawings (rasterised once) open
  read-only.
- **Honest saves.** Before writing, the save dialog names what the chosen
  format cannot keep, and a format that cannot hold the image refuses with
  a plain OK box. Colour profiles are kept where the format allows, and
  Image > Color Profile... shows, assigns or converts them to sRGB.
- **Opening and saving.** Several open images in a thumbnail strip, with
  named groups and multi-select; drag and drop of many files at once, to open
  or to import as layers; Open Recent; Save All; and Save Batch As..., which
  names each image from a pattern such as `TROO{A}1` or `BRICK{n:2}`.
- **Palettes.** Load Palette reads a WAD's PLAYPAL, raw and JASC `.pal`,
  GIMP `.gpl`, Adobe `.act`, Paint.NET `.txt`, a PNG's palette and a Build
  game's `PALETTE.DAT`, and either attaches it or remaps onto it with
  Ordered, Floyd-Steinberg or Atkinson dithering. Save Palette As writes
  raw, JASC, GIMP, Adobe and Paint.NET palettes. Recolour Entries sets,
  shifts, colorizes, tints or ramps marked entries, and can aim them at a
  target hue, saturation or lightness. The palette sorts in the view only
  or for real. A favourites strip holds up to 256 colours, with 16 stock
  sets including DawnBringer 32.
- **Painting tools.** Pencil (one pixel, with Pixel-perfect), Brush, Eraser,
  Spray, Smudge, Clone Stamp (with Match tone), Liquify, Effect Brush (most
  adjustments and effects painted on, plus Dodge, Burn and Sponge) and Smart
  Fill Brush. Sized tools take Round, Full round or Square tips, even sizes,
  hardness and anti-aliasing; the Brush and Spray paint in any blend mode.
  On an indexed image soft edges stipple between existing indices.
- **More tools.** Fill and Recolour with tolerance, per-channel limits and
  Contiguous or Global matching (a fill re-tunes after the click);
  Gradient in five shapes; Shapes with 18 figures; Line/Curve paths with
  straight, Bezier or spline nodes and end caps; Text typed on the canvas,
  wrapped in a frame and styled with outline, shadow, glow and gradient
  fill; Picker; and optional Pan and Zoom tools. Gradient, shapes, lines
  and text stay editable until landed.
- **Painting aids.** Mirror painting across movable lines; View > Tiling,
  where strokes, shapes and fills wrap across the seams, with repeat
  intervals and brick offsets; an outline of each dab at the pointer;
  rulers, a pixel grid and zoom from 1/32 to 64x. A Reference panel keeps
  pictures of any colour depth in view while drawing, picks colours from
  them (the nearest palette entry in an indexed image) and can show one
  under or over the canvas; it is never saved with the image.
- **Selections.** Rectangle, ellipse, lasso and Wand (tolerance and
  per-channel limits), with add, subtract and intersect; Select by Colour,
  Select Palette Range, Invert Selection and Feather Selection. Move
  Selection and Move Selection Bounds drag, resize and rotate, resampling
  with Nearest Neighbor, Bilinear, Bicubic, Lanczos, Supersampling or
  RotSprite. Cut, copy and paste keep indices, and Paste from History offers
  the last ten cuts and copies.
- **Layers and animation.** Layers in both kinds of image, with opacity and
  twelve blend modes on truecolour; nested groups with Pass Through; lock,
  multi-select, Merge Selected Layers, per-layer flip, rotate and offset,
  Alpha from Layer and Import from File. GIF, APNG and WebP frames open as
  layers: Frame View, onion skin, playback, per-frame delays and loop
  count, and sprite sheets sliced (by grid or by detection) or packed.
- **Whole-image commands.** Crop to Selection, Auto-Crop, Resize Image in
  six modes, Canvas Size, a wrapping Offset for tiling seams, flips,
  rotations, Flatten Image and Image Statistics.
- **Doom work.** Sprite offsets stay exact through flips and rotations. The
  Sprite Offsets editor (`O`) has SLADE's presets and arithmetic, a 320x200
  HUD view, a ghost of another frame or of the previous one by sprite name
  (TROOB1 against TROOA1), and Copy and Apply across images. Doom pictures
  open with a chosen transparent index (247 by default). Light Preview and
  Palette Cycle show a light level, fog or colour cycle without changing a
  pixel, with COLORMAP, FOGMAP and Boom colormaps read from a WAD, pk3 or
  lump; Apply Colormap and Apply Translation bake a light level or a ZDoom
  `Translation` into the indices with Zandronum's or UZDoom's arithmetic.
  View > Aspect-Corrected View draws pixels at the shape an old game's
  screen gives them, picked under View > Pixel Aspect: 1.2 times taller for
  320x200 games, 1.17 or 1.67 times wider for 256x224 and 160x200 modes, or
  a custom shape. Image > Make Brightmap... and Effects > Texture > Normal
  Map... build GZDoom brightmaps and normal maps. WADs and pk3s are only
  ever read, never written.
- **Sprite Check.** Image > Sprite Check... opens a panel that lists likely
  mistakes in the active layer (stray pixels, pinholes, semi-transparent
  pixels, and orphan pixels and doubled corners on flat-colour art), marks
  each on the canvas, goes to one on a double-click, and fixes the
  mechanical ones, each Fix or a rule's Fix all as one undoable step.
- **Adjustments**, 33 in three submenus, two of them under Doom work
  above. Tone: Levels, Curves, Brightness /
  Contrast, Auto Level, Auto Level and Midtones, Auto Contrast, Exposure,
  Shadows/Highlights, Posterize and Threshold. Colour: Hue / Saturation by
  colour range, Channel Mixer, Color Balance, Colorize, Tint, Sepia,
  Greyscale, Greyscale Mix, Invert Colours, Vibrance, White Balance,
  Gradient Map (importing GIMP, Krita, SVG and Paint.NET gradients),
  Metallize, Match Colours and Shift to Target. Alpha: Colour to
  Transparency, Colour to Alpha, Remove Background, Alpha Threshold, Luma /
  Alpha and Set All Alpha to Max. The Recolour Wizard chains adjustments per
  colour range into a saved recipe, and can aim a region's Quick adjust at a
  target hue, saturation or lightness, soft edges allowed for. Its Pick from
  Image fits a range to the clicked colour's group in the image ("Dark
  reds"), stopping short of the colours around it, and names the region.
  Regions from This Image lists the colour groups an image holds, by family
  and by dark, plain and light, plus the palette's ramps on an indexed
  image, and adds the ticked ones as fitted, named regions that one Undo
  takes back. The wizard's Goal dialog takes a described result instead ("the dark
  reds change colour to blue, keeping light and dark", darker, more vivid,
  warmer, a shade or tint, more contrast) and sets up the region, Quick
  adjust and any step that get there, named by what the colours become; Undo
  Goal takes it back, and reopening the goal changes it in place. Color
  Lookup applies `.cube`
  tables. On an indexed image most adjustments recolour the palette and no
  index moves.
- **Effects**, 58 in eight submenus. Blur and Sharpen: Blur, Box, Motion,
  Radial, Zoom and Surface Blur, Sharpen, Local Contrast and a pixel-art
  Anti-alias. Distort: Swirl, Twist, Sine Wave, Wobble, Dents, Skew,
  Kaleidoscope, Polar Coordinates, 3D Perspective, Vanishing Point, Frosted
  Glass, Jitter / Displacement, Panel Shift and RGB Split. Edges: Outline,
  Drop Shadow, Glow, Edge Detection, Morphology, Bleed Edges and Feather
  Alpha. Noise: Add Noise, Reduce Noise, Median, Despeckle, Scatter Colours
  and Simplify Regions. Render: Clouds, Grid, Checkerboard, Stripes and
  Maze. Stylize: Bevel, Emboss, Dither, Pixelate, Crystallize, Oil Paint,
  Pastel, Extremes Gradient, Vignette and Quantize. Texture: Smart Fill
  (a hole filled from its surroundings, quick on large selections: a 300x300
  one in a 5000x5000 image takes about a minute or less on four cores at the
  defaults; OK keeps the finished preview's fill instead of running it
  again), Make Seamless, Relight and Normal Map. Animation: Frame
  Jitter, Gradient Map per Frame and Hue Shift per Frame. Also Style
  Transfer, Displace by Map and Synthesise Texture. Effects that move or
  copy pixels run on indexed images using only the indices already there.
- **Operation dialogs** preview live on the canvas off the UI thread, save
  presets, explain each setting behind a **?** button, reset one value or
  all, and run on several layers or images at once. Repeat Last
  Effect (`Ctrl+F`) applies the last one again.
- **History.** Every edit is undoable: 500 steps per image within 512 MiB,
  a History panel to click back through, and Undo Across Images for a run
  over several images.
- **Macros, scripts and addons.** Record a macro, edit its steps, give it a
  key, or build one from steps already in the history. Python scripts get a
  small `daub` API, from the Scripts menu, the Python Console or the command
  line (`--run-script`, no window). Addons add tools, operations or window
  hooks in Python, asked about before they first run, or describe a colour
  adjustment as code-free JSON. `--no-addons` turns all code off.
- **Settings.** Every command is rebindable, with a secondary key, mouse
  wheel rows and a clash check. Tool defaults and keys are stored as
  differences from the shipped ones. Settings export and import with a
  backup. 44 built-in themes, a theme editor, and theme files.
- **Help** built in: an illustrated topic book (Help > Help Contents), a
  filterable Keyboard Shortcuts list, the Session Log and Diagnostics. Help >
  Find Command... (`Ctrl+Shift+P`) searches every command, effect, adjustment,
  tool, macro, script and recipe by name, shows where each lives in the
  menus, and lists one that cannot run right now greyed with the reason. A
  greyed menu item explains why in its tooltip. Help > Perf Trace records
  where the time goes in strokes, effects, undo, opening, saving, repaints
  and freezes, as text to copy into a bug report about slowness.
- **Safety.** Saving is atomic and keeps the file's permissions; closing or
  quitting asks before discarding unsaved work, unless you turn that off.
  An unhandled error writes a local crash report, with folders named after
  your login masked, and sends nothing anywhere.
- **Running it.** `LAUNCH_daubED_LinuxMac.sh` or `LAUNCH_daubED_Windows.bat`
  sets up a `.venv` with PyQt5, numpy, Pillow and resvg_py and starts the
  program (the Windows and macOS routes are untested), or run
  `python -m daubed.app` in your own venv. AVIF needs Pillow 11.3 or later.
- **Build your own.** `packaging/` builds a self-contained Linux folder and
  an AppImage with PyInstaller, on the host or in a pinned Debian 12
  container, carrying the licence texts of the libraries bundled.
- **Windows download.** A 64-bit Windows build, a zip to extract and run with
  no Python install, built and start-up checked on a hosted Windows runner
  and run by hand on Windows 10, saving over a file Explorer is previewing
  included.
- **macOS download.** A zipped app for Apple Silicon Macs (macOS 14 or
  later), not notarized, built and start-up checked on a hosted macOS
  runner only.
- **Speed bench.** `daubED --bench` in a downloaded build, or
  `python -m daubed.perf_bench` from source, times a fixed set of effects,
  saves, loads and redraws and writes a plain report, `daubED-bench.txt`;
  `--compare` lines two reports up cell by cell.
- Licensed GPL-3.0-or-later.
