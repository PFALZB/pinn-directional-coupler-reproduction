from __future__ import annotations

from pathlib import Path

import fitz
from PIL import Image, ImageChops


HERE = Path(__file__).resolve().parent
OUTPUT_DIR = HERE / "outputs"
SOURCE = OUTPUT_DIR / "figure4_bpm_robustness_preview.pdf"
OUTPUT = OUTPUT_DIR / "device_robustness_updated.pdf"
PNG = OUTPUT_DIR / "device_robustness_updated.png"

# The v4 render has 16.81 mm top and 9.06 mm bottom whitespace around all
# non-white artwork. Keep about 2 mm at both ends after cropping.
TOP_CROP_MM = 14.81
BOTTOM_CROP_MM = 6.20
MM_TO_PT = 72.0 / 25.4


def main() -> None:
    with fitz.open(SOURCE) as source:
        page = source[0]
        media = page.mediabox
        top_crop = TOP_CROP_MM * MM_TO_PT
        bottom_crop = BOTTOM_CROP_MM * MM_TO_PT
        new_media = fitz.Rect(
            media.x0,
            media.y0 + bottom_crop,
            media.x1,
            media.y1 - top_crop,
        )
        page.set_mediabox(new_media)
        source.save(OUTPUT, garbage=4, deflate=True)

    with fitz.open(OUTPUT) as cropped:
        page = cropped[0]
        width_mm = page.rect.width / MM_TO_PT
        height_mm = page.rect.height / MM_TO_PT
        if abs(width_mm - 177.0) > 0.05:
            raise RuntimeError(f"Unexpected cropped width: {width_mm:.3f} mm")
        if not 110.0 <= height_mm <= 111.0:
            raise RuntimeError(f"Unexpected cropped height: {height_mm:.3f} mm")
        page.get_pixmap(dpi=600, alpha=False).save(PNG)

    image = Image.open(PNG).convert("RGB")
    diff = ImageChops.difference(image, Image.new("RGB", image.size, "white"))
    nonwhite = diff.convert("L").point(lambda value: 255 if value > 16 else 0)
    bbox = nonwhite.getbbox()
    assert bbox is not None
    margins_mm = (
        bbox[1] * 25.4 / 600,
        (image.height - bbox[3]) * 25.4 / 600,
    )
    if min(margins_mm) < 1.8:
        raise RuntimeError(f"Artwork is too close to the crop edge: {margins_mm}")
    print(f"source: {SOURCE}")
    print(f"cropped PDF: {OUTPUT}")
    print(f"preview PNG: {PNG} ({image.width} × {image.height} px @ 600 dpi)")
    print(f"cropped page: {width_mm:.2f} × {height_mm:.2f} mm")
    print(f"remaining top/bottom margins: {margins_mm[0]:.2f}/{margins_mm[1]:.2f} mm")


if __name__ == "__main__":
    main()

