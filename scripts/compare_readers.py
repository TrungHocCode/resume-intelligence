"""Compare OCR with a vision language model on the same images. Needs the image part of the model:

    python scripts/compare_readers.py <browser.exe> <mmproj.gguf> experiments/7_ocr_or_vlm.json

Groups: our scans and photos, Vietnamese scans (scripts/vietnamese.txt), and pictures that hold text or none.
"""

import base64
import io
import json
import os
import re
import sys
import tempfile
import time
import unicodedata
from collections import Counter
from pathlib import Path

import fitz
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import make_resumes  # noqa: E402
from src.llm import LLM  # noqa: E402
from src.load import _boxes_to_text, list_resumes, ocr_boxes, order_boxes  # noqa: E402

DATA = HERE.parent / "data"
PROMPT = (
    "Copy all text in this image exactly as it is written, line by line. Keep every accent, number and spelling "
    "mistake. Read one column completely before the next. Do not translate, correct, explain or add anything. "
    "If the image has no text, answer only: NO TEXT"
)
# Pictures as they appear inside resumes: (name, style, lines). The last two hold no text.
PICTURES = [
    ("certificate", "border:3mm double #b08d2f;text-align:center;font-family:'Times New Roman';padding:8mm",
     ["Certificate of Completion", "This certifies that", "Helena Brandt", "passed the course", "Advanced Financial Modeling",
      "Rhine Valley Academy", "Issued 14 March 2024", "Certificate No. RVA-88214-K"]),
    ("badge", "background:#123f6d;color:#fff;border-radius:50%;width:60mm;height:60mm;text-align:center;padding-top:16mm;font:bold 10pt Arial",
     ["CLOUDPEAK", "Certified Data Engineer", "Professional", "Valid until 2027"]),
    ("skills", "background:#f3f3f3;font:11pt Calibri;padding:4mm", ["Python 90%", "Tableau 75%", "SAS 60%", "Kotlin 35%"]),
    ("transcript", "font:9pt Arial;padding:3mm;border:1px solid #000",
     ["Course Credits Grade", "Econometrics II 6 1.7", "Corporate Finance 5 2.3", "Tax Law 4 1.3", "Final average 1.82"]),
    ("award", "background:linear-gradient(#fff3d0,#e2b84a);text-align:center;font:bold 13pt Georgia;padding:10mm",
     ["Employee of the Year 2023", "Tomas Lindqvist", "Nordkap Shipping", "for saving 412,000 euros"]),
    ("vietnamese_certificate", "border:2mm solid #a3262a;text-align:center;font-family:'Times New Roman';padding:8mm",
     ["CHỨNG CHỈ HÀNH NGHỀ", "Phạm Thị Quỳnh Như", "Kế toán trưởng", "Số 0417/KTT", "Hà Nội, ngày 9 tháng 5 năm 2022"]),
    ("small_print", "font:6.5pt Arial;padding:3mm", ["Licence 7741-B issued by the Harbour Safety Board", "Holder: Ama Owusu, renewed 02.11.2025"]),
    ("typo", "font:12pt Arial;padding:4mm", ["Cerificate of Attendence", "Micheal Johnsson", "Projekt Managment Basics, 2021"]),
    ("portrait", "width:40mm;height:50mm;background:radial-gradient(circle at 50% 38%,#e3b48e 0 26%,transparent 27%),"
     "radial-gradient(circle at 50% 105%,#26364f 0 45%,#a9bfd0 46%)", []),
    ("logo", "width:45mm;height:45mm;background:conic-gradient(#0b7,#07b,#b07,#0b7);border-radius:50%", []),
]


def words(text: str) -> Counter:
    return Counter(re.findall(r"\w+", unicodedata.normalize("NFC", text).casefold()))


def source_text(block: str) -> str:
    lines = [re.sub(r"^(#+|=|~|@|%|-|\*|\|) (> )?", "", line) for line in block.splitlines()[1:] if line != "---"]
    return "\n".join(lines).replace("¦", "|")


def pages(path: Path) -> list[Image.Image]:
    if path.suffix != ".pdf":
        return [Image.open(path).convert("RGB")]
    pixmaps = [page.get_pixmap(dpi=200) for page in fitz.open(path)]
    return [Image.frombytes("RGB", (p.width, p.height), p.samples) for p in pixmaps]


def samples(browser: str) -> list[tuple[str, str, list[Image.Image], str]]:
    """(group, name, images, true text)"""
    result = []
    blocks = {}
    for source in ("resumes.txt", "finance.txt", "vietnamese.txt"):
        for block in re.split(r"^=== ", (HERE / source).read_text(encoding="utf-8"), flags=re.M)[1:]:
            blocks[block.split("|")[0].strip()] = block
    for folder, group in (("resumes", "scans"), ("finance", "scans"), ("vietnamese", "vietnamese")):
        for name, path in list_resumes(DATA / folder).items():
            if path.suffix != ".pdf" or not fitz.open(path)[0].get_text().strip():
                result.append((group, name, pages(path), source_text(blocks[name])))
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        for name, style, lines in PICTURES:
            html = f"<!doctype html><meta charset=utf-8><style>@page{{size:90mm 80mm;margin:3mm}}*{{print-color-adjust:exact}}</style><div style=\"{style}\">"
            (Path(folder) / "a.html").write_text(html + "".join(f"<div>{line}</div>" for line in lines) + "</div>", encoding="utf-8")
            pdf = make_resumes.print_pdf(browser, Path(folder) / "a.html")
            result.append(("pictures", name, pages(pdf)[:1], "\n".join(lines)))
    return result


def read_ocr(image: Image.Image) -> str:
    return _boxes_to_text(order_boxes(ocr_boxes(image), float(image.width)))


def read_vlm(image: Image.Image, llm: LLM) -> str:
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    url = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()
    reply = llm._post("chat", "/v1/chat/completions", {
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": PROMPT}]}],
        "temperature": 0, "seed": 0, "max_tokens": 3000, "cache_prompt": False,
        "chat_template_kwargs": {"enable_thinking": False},
    })
    text = reply["choices"][0]["message"]["content"].strip()
    return "" if text == "NO TEXT" else text


def main(browser: str, mmproj: str, output: str) -> None:
    os.environ["LLAMA_ARG_MMPROJ"] = mmproj
    rows = []
    with LLM() as llm:
        todo = samples(browser)
        read_ocr(todo[0][2][0]), read_vlm(todo[-1][2][0], llm)  # so that loading is not timed
        for group, name, images, truth in todo:
            for reader, read in (("ocr", read_ocr), ("vlm", lambda image: read_vlm(image, llm))):
                start = time.perf_counter()
                text = "\n".join(map(read, images))
                seconds = time.perf_counter() - start
                want, got = words(truth), words(text)
                rows.append({
                    "group": group, "name": name, "reader": reader, "pages": len(images), "seconds": round(seconds, 2),
                    "true_words": want.total(), "missing": sorted((want - got).elements()),
                    "extra": sorted((got - want).elements()), "text": text,
                })
                print(group, name, reader, f"{seconds:.1f}s", "missing", rows[-1]["missing"][:12], "extra", rows[-1]["extra"][:12], flush=True)
    summary = {}
    for group in dict.fromkeys(row["group"] for row in rows):
        for reader in ("ocr", "vlm"):
            part = [row for row in rows if (row["group"], row["reader"]) == (group, reader)]
            total = sum(row["true_words"] for row in part)
            missing, extra = (sum(len(row[key]) for row in part) for key in ("missing", "extra"))
            summary[f"{group}, {reader}"] = {
                "images": len(part), "true_words": total, "missing_words": missing, "missing_rate": round(missing / total, 4),
                "extra_words": extra, "seconds_per_page": round(sum(r["seconds"] for r in part) / sum(r["pages"] for r in part), 2),
            }
    Path(output).write_text(json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
