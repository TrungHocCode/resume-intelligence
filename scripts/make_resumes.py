"""Create the fictional resumes in data/resumes, data/finance and data/vietnamese. Needs Microsoft Edge or Chrome to print the pages.

    python scripts/make_resumes.py "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe"

Text format in scripts/resumes.txt, finance.txt and vietnamese.txt:
    === id | layout | output | font     start of a resume
    # name   = headline   ~ contact line
    ## Title            section ("## > Title" puts it in the second column)
    @ left | right      heading row with a date (¦ prints a | inside it)
    % left | right      italic row under it
    - bullet   * a, b   tags   | a | b   table row   ---   page break
"""

import html
import io
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import fitz
import numpy as np
from PIL import Image, ImageFilter

HERE = Path(__file__).resolve().parent
SETS = {"resumes.txt": HERE.parent / "data" / "resumes", "finance.txt": HERE.parent / "data" / "finance",
        "vietnamese.txt": HERE.parent / "data" / "vietnamese"}

BASE = """@page{size:A4;margin:0} *{box-sizing:border-box} body{margin:0;font-size:10.5pt;line-height:1.38;color:#222}
.page{padding:15mm 16mm} h1{font-size:23pt;margin:0;line-height:1.15} .sub{font-size:12.5pt;margin:1mm 0}
h2{font-size:12.5pt;margin:4.5mm 0 1.5mm} p{margin:1mm 0} ul{margin:.8mm 0 2.5mm;padding-left:5mm}
.row{display:flex;justify-content:space-between;gap:6mm;font-weight:bold;margin-top:2mm} .row span+span{white-space:nowrap;font-weight:normal}
.it,.it span+span{font-style:italic;font-weight:normal}
td{padding:1mm 3mm;border:.3mm solid #999} table{border-collapse:collapse} .break{break-before:page;height:15mm}
.tag{display:inline-block;border:.3mm solid #888;border-radius:2mm;padding:.3mm 2mm;margin:.6mm}
.cols{display:grid;gap:8mm} """
LAYOUTS = {
    # The common one-column LaTeX resume: company and city on one line, title and dates on the next.
    "latex": "body{font-size:9.5pt} header{text-align:center} h2{font-variant:small-caps;border-bottom:.2mm solid #000} "
             ".row+.it{margin-top:0}",
    "single": "h2{border-bottom:.3mm solid #555}",
    "plain": "h2{text-transform:uppercase;letter-spacing:.4mm} header{text-align:center}",
    "two": ".cols{grid-template-columns:1fr 1fr} h2{color:#1b4f8f}",
    "right": ".cols{grid-template-columns:2.3fr 1fr} aside{background:#eef1f4;padding:3mm} h2{color:#7a2f2f}",
    "left": ".page{padding:0} .cols{grid-template-columns:62mm 1fr;gap:0;min-height:255mm} "
            "aside{order:-1;background:#24364b;color:#fff;padding:12mm 6mm} main{padding:8mm 10mm} header{background:#24364b;color:#fff;padding:12mm 6mm 6mm}",
    # The sidebar is about 17% of the page, less than an ordinary column needs in the loader.
    "narrow": ".page{padding:12mm 9mm} .cols{grid-template-columns:34mm 1fr;gap:7mm} "
              "aside{order:-1;font-size:8.5pt;border-right:.3mm solid #aaa;padding-right:3mm} aside h2{font-size:10pt}",
    "band": ".page{padding:0} header{background:#0f6b62;color:#fff;padding:12mm 16mm 8mm} .cols{padding:4mm 16mm} "
            "h2{color:#0f6b62;border-left:2mm solid #0f6b62;padding-left:3mm}",
    "timeline": ".row{flex-direction:row-reverse;justify-content:flex-end} .row span+span{width:36mm;color:#555} "
                "main ul{margin-left:42mm} h2{border-top:.6mm solid #222;padding-top:1mm}",
}


def to_html(lines: list[str], layout: str, font: str, kind: str) -> str:
    head, main, side, target = [], [], [], None
    esc = html.escape
    for line in filter(str.strip, lines):
        mark, _, rest = line.partition(" ")
        rest = rest.strip()
        if mark == "##":
            target = side if rest.startswith(">") else main
            target.append(f"<h2>{esc(rest.lstrip('> '))}</h2>")
        elif mark == "#":
            head.append(f"<h1>{esc(rest)}</h1>")
        elif mark == "=":
            head.append(f"<div class=sub>{esc(rest)}</div>")
        elif mark == "~":
            head.append(f"<p>{esc(rest)}</p>")
        elif line.strip() == "---":
            target.append("<div class=break></div>")
        elif mark in "@%":
            cells = "".join(f"<span>{esc(x.strip()).replace('¦', '|')}</span>" for x in rest.split("|"))
            target.append(f"<div class='row{' it' * (mark == '%')}'>{cells}</div>")
        elif mark == "-":
            target.append(f"<ul><li>{esc(rest)}</li></ul>")
        elif mark == "*":
            target.append("".join(f"<span class=tag>{esc(x.strip())}</span>" for x in rest.split(",")))
        elif mark == "|":
            target.append("<table><tr>" + "".join(f"<td>{esc(x.strip())}</td>" for x in rest.split("|")) + "</tr></table>")
        else:
            target.append(f"<p>{esc(line)}</p>")
    aside = f"<aside>{''.join(side)}</aside>" if side else ""
    body = "".join(main).replace("</ul><ul>", "").replace("</table><table>", "")
    aside = aside.replace("</ul><ul>", "").replace("</table><table>", "")
    columns = "cols" if side else ("cols" if layout == "band" else "")
    if "latex" in (layout, kind):  # printed bullets are text, a list marker would get lost
        body, aside = (part.replace("<li>", "<li>• ") for part in (body, aside))
    return (
        f"<!doctype html><meta charset=utf-8><title>Resume</title><style>{BASE}{LAYOUTS[layout]}"
        f"{'ul{list-style:none}' if 'latex' in (layout, kind) else ''}"
        f"body{{font-family:'{font}'}}</style><div class=page><header>{''.join(head)}</header>"
        f"<div class='{columns}'><main>{body}</main>{aside}</div></div>"
    )


def scan(image: Image.Image, rng, photo: bool = False) -> Image.Image:
    """Imitate a scanner, or a phone photo of the page on a desk."""
    w, h = image.size
    if photo:
        canvas = Image.new("RGB", (int(w * 1.12), int(h * 1.1)), (96, 78, 62))
        canvas.paste(image, (int(w * 0.06), int(h * 0.05)))
        w, h = canvas.size
        a, b, c, d = rng.uniform(0.01, 0.035, 4)
        corners = [(-a * w, -b * h), (-c * w, h * (1 + d)), (w * (1 + b), h * (1 + a)), (w * (1 + d), -c * h)]
        image = canvas.transform((w, h), Image.Transform.QUAD, [v for p in corners for v in p], Image.Resampling.BICUBIC)
    else:
        image = image.convert("L").rotate(rng.uniform(-1.3, 1.3), Image.Resampling.BICUBIC, fillcolor=250).convert("RGB")
    pixels = np.asarray(image.filter(ImageFilter.GaussianBlur(0.7)), dtype=np.float32)
    shade = np.linspace(1.0, 0.72 if photo else 0.95, pixels.shape[1])[None, :, None]
    return Image.fromarray(np.clip(pixels * shade + rng.normal(0, 5, pixels.shape), 0, 255).astype(np.uint8))


def without_spaces(pdf: bytes, font: str) -> fitz.Document:
    """Set every word again at its place without space characters, as LaTeX does."""
    fonts = {
        (bold, italic): fitz.Font(fontfile=f"C:/Windows/Fonts/{font.lower()}{'z' if bold and italic else 'b' * bold + 'i' * italic}.ttf")
        for bold in (False, True) for italic in (False, True)
    }
    source, output = fitz.open(stream=pdf, filetype="pdf"), fitz.open()
    for old in source:
        new = output.new_page(width=old.rect.width, height=old.rect.height)
        for drawing in old.get_drawings():  # the lines under the headings
            for item in drawing["items"]:
                if item[0] == "re" and drawing["fill"] and max(drawing["fill"]) < 0.5:
                    new.draw_rect(item[1], color=None, fill=drawing["fill"])
        for block in old.get_text("rawdict")["blocks"]:
            for span in (span for line in block.get("lines", []) for span in line["spans"]):
                writer = fitz.TextWriter(new.rect)
                word, start = "", None
                for char in [*span["chars"], {"c": " "}]:
                    if char["c"].isspace():
                        if word:
                            writer.append(start, word, fonts[bool(span["flags"] & 16), bool(span["flags"] & 2)], span["size"])
                        word = ""
                    else:
                        start = start if word else char["origin"]
                        word += char["c"]
                writer.write_text(new)
    output.subset_fonts()
    return output


def write(out: Path, name: str, kind: str, pdf: bytes, font: str) -> None:
    number = int(re.sub(r"\D", "", name))
    rng = np.random.default_rng(number)
    doc = without_spaces(pdf, font) if kind == "latex" else fitz.open(stream=pdf, filetype="pdf")
    if kind in ("pdf", "latex"):
        doc.set_metadata({})
        doc.save(out / f"{name}.pdf", garbage=4, deflate=True)
        return
    dpi = 110 if kind == "lowjpg" else 170
    pages = [Image.frombytes("RGB", (p.width, p.height), p.samples) for p in (page.get_pixmap(dpi=dpi) for page in doc)]
    if kind == "scan":
        output = fitz.open()
        for page in pages:
            buffer = io.BytesIO()
            scan(page, rng).save(buffer, "JPEG", quality=72)
            output.new_page(width=595, height=842).insert_image(fitz.Rect(0, 0, 595, 842), stream=buffer.getvalue())
        output.save(out / f"{name}.pdf")
        return
    assert len(pages) == 1, f"{name}: an image holds one page, not {len(pages)}"
    if kind == "png":
        pages[0].save(out / f"{name}.png", optimize=True)
    else:
        scan(pages[0], rng, photo=kind == "photo").save(out / f"{name}.jpg", quality=80)


def main(browser: str) -> None:
    for source, out in SETS.items():
        make(browser, HERE / source, out)


def print_pdf(browser: str, page: Path) -> Path:
    pdf = page.with_suffix(".pdf")
    subprocess.run(
        [browser, "--headless", "--disable-gpu", "--no-pdf-header-footer", f"--user-data-dir={page.parent}/profile",
         f"--print-to-pdf={pdf}", page.as_uri()], check=True, capture_output=True, timeout=90)
    return pdf


def make(browser: str, source: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    blocks = re.split(r"^=== ", source.read_text(encoding="utf-8"), flags=re.M)[1:]
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        for block in blocks:
            first, *lines = block.splitlines()
            name, layout, kind, font = (part.strip() for part in first.split("|"))
            page, pdf = Path(folder, f"{name}.html"), Path(folder, f"{name}.pdf")
            page.write_text(to_html(lines, layout, font, kind), encoding="utf-8")
            print_pdf(browser, page)
            write(out, name, kind, pdf.read_bytes(), font)
            print(name, kind, len(fitz.open(pdf)), "pages")


if __name__ == "__main__":
    main(sys.argv[1])
