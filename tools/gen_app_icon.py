#!/usr/bin/env python3
"""Export the editable SVG to the PNG shared by Qt and the Linux AppImage.

    .venv/bin/python3 tools/gen_app_icon.py

The Windows build's `.ico` and the macOS build's `.icns` are rendered from the
same SVG by `write_ico` and `write_icns`, which `packaging/daubed.spec` calls
into its work directory, so no binary icon is checked in beside the master.
"""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

import resvg_py
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
MASTER_PATH = Path(__file__).with_name("app_icon.svg")
OUT_PATH = ROOT / "daubed" / "app_icon.png"
#: The sizes Windows picks from for a window, the taskbar, Explorer and Start.
ICO_SIZES = (16, 24, 32, 48, 64, 128, 256)
#: The sizes an `.icns` holds, up to the 1024 px Retina slot for 512 pt; given
#: only the 256 px PNG, PyInstaller would upscale it into the larger slots.
ICNS_SIZES = (16, 32, 64, 128, 256, 512, 1024)


def render(size: int | None = None) -> Image.Image:
    """The master as RGBA, at its own size or `size` pixels square. Rendered
    per size rather than downscaled, so small icons keep crisp edges."""
    if size is None:
        png = resvg_py.svg_to_bytes(svg_path=str(MASTER_PATH))
    else:
        png = resvg_py.svg_to_bytes(svg_path=str(MASTER_PATH), width=size, height=size)
    with Image.open(BytesIO(png)) as image:
        return image.convert("RGBA")


def write_ico(path: Path) -> None:
    images = [render(size) for size in ICO_SIZES]
    images[-1].save(
        path,
        format="ICO",
        sizes=[(size, size) for size in ICO_SIZES],
        append_images=images[:-1],
    )


def write_icns(path: Path) -> None:
    images = [render(size) for size in ICNS_SIZES]
    images[-1].save(path, format="ICNS", append_images=images[:-1])


def main() -> None:
    render().save(OUT_PATH, optimize=True)
    print(f"wrote {OUT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
