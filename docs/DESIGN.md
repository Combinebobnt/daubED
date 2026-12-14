# Why daubED exists, and the decisions it rests on

## Why this exists

Many editors corrupt indexed images on save. Pinta loads every image
as 32-bit BGRA and saves through gdk-pixbuf with no options set, so an
indexed PNG comes back truecolour, its palette and bit depth gone. Neither
Pinta nor Paint.NET preserves ancillary PNG chunks, so `grAb` (a
non-standard chunk some engines use to carry a sprite's offsets) is silently
dropped. Game graphics are where this hurts most: in real sprite sets most
of the PNGs carry `grAb` and most of the textures are indexed, some at 4
bits per pixel.

Round-tripping those files without damage is the reason this program exists.

Beyond that: a compact UI with a real menu bar and colourful, labelled icons,
rather than the sparse monochrome-glyph style current toolkits push; and
saving that works, every time, without becoming a debugging session.

## Design decisions

- **Indexed documents keep indices as the authoritative pixels.** A real
  palette can contain duplicate colours (Doom's does, and the index sprites
  usually keep transparent repeats its black), so converting to RGB
  and quantising back can punch holes in an image purely by colour proximity.
  Indices are never derived.
- **Layers work in both document types.** Truecolour documents get opacity and
  the twelve separable blend modes (Multiply, Screen, Overlay, Darken,
  Lighten, Colour Dodge, Colour Burn, Hard Light, Soft Light, Difference,
  Exclusion and plain Normal) blended in sRGB on stored values, so the result
  matches what every other editor makes of the same file. Indexed documents
  stack by topmost non-transparent pixel, because blending palette indices is
  meaningless; blending an indexed document prompts converting it to
  truecolour first.
- **Compositing is CPU-only**, behind a narrow seam so a GPU backend can be
  added later without disturbing anything else. Truecolour composites in
  numpy; indexed documents composite in index
  space, which is faster still and makes the on-screen image and the saved
  file the same computation.
- **The PNG codec is ours.** Pillow drops `pHYs` and rewrites `PLTE` for 4-bit
  images, so it is a fallback decoder only.

`AGENTS.md` holds the rules the code is written to, and `docs/CODECS.md`
explains each file format's fidelity tier.
