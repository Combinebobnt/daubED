#!/usr/bin/env python3
"""Export the editable SVG to the PNG shared by Qt and the Linux AppImage.

    .venv/bin/python3 tools/gen_app_icon.py
"""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

import resvg_py
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
MASTER_PATH = Path(__file__).with_name("app_icon.svg")
OUT_PATH = ROOT / "daubed" / "app_icon.png"


def main() -> None:
    png = resvg_py.svg_to_bytes(svg_path=str(MASTER_PATH))
    with Image.open(BytesIO(png)) as image:
        image.convert("RGBA").save(OUT_PATH, optimize=True)
    print(f"wrote {OUT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
