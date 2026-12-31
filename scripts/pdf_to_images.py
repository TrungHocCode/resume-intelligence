"""Turn PDFs with text into PDFs that hold only page images, under the same names, so the same labels can score them:

    python scripts/pdf_to_images.py data/finance <output folder> <clean, photo or sent>

clean: the page as it is. photo: a phone photo of the page on a desk. sent: that photo after a chat app shrank it to
1280 pixels. Files that are images already are copied.
"""

import io
import shutil
import sys
import zlib
from pathlib import Path

import fitz
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_resumes import scan  # noqa: E402


def convert(source: Path, out: Path, style: str) -> None:
    doc = fitz.open(source) if source.suffix == ".pdf" else None
    if not doc or not any(page.get_text().strip() for page in doc):
        shutil.copy(source, out)
        return
    rng = np.random.default_rng(zlib.crc32(source.stem.encode()))
    output = fitz.open()
    for page in doc:
        pix = page.get_pixmap(dpi=200)
        image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        if style != "clean":
            image = scan(image, rng, photo=True)
        if style == "sent":
            image.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
        buffer = io.BytesIO()
        image.save(buffer, "JPEG", quality={"clean": 90, "photo": 80, "sent": 60}[style])
        height = 595 * image.height / image.width
        output.new_page(width=595, height=height).insert_image(fitz.Rect(0, 0, 595, height), stream=buffer.getvalue())
    output.save(out / source.name)


if __name__ == "__main__":
    folder, out, style = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    out.mkdir(parents=True, exist_ok=True)
    for file in sorted(folder.iterdir()):
        convert(file, out, style)
