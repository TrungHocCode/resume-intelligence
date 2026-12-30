"""Write .store/label_check.html: every labeled resume next to its labels, for checking by eye.

    python scripts/label_sheet.py

When a label is right (or fixed), set its "checked" to true in labels/.
"""

import base64
import html
import json
import sys
from pathlib import Path

import fitz

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.load import list_resumes  # noqa: E402

FILES = list_resumes(ROOT / "data" / "resumes")
LABELS = ROOT / "labels"


def pictures(resume_id: str) -> str:
    result = ""
    for page in fitz.open(FILES[resume_id]):
        zoom = 1000 / page.rect.width
        data = base64.b64encode(page.get_pixmap(matrix=fitz.Matrix(zoom, zoom)).tobytes("jpeg")).decode()
        result += f"<p>Page {page.number + 1}</p><img src='data:image/jpeg;base64,{data}' alt='{resume_id}'>"
    return result


def show(value) -> str:
    if isinstance(value, dict):
        return "<dl>" + "".join(f"<dt>{html.escape(k)}</dt><dd>{show(v)}</dd>" for k, v in value.items()) + "</dl>"
    if isinstance(value, list) and value and isinstance(value[0], dict):
        return "<ol>" + "".join(f"<li>{show(v)}</li>" for v in value) + "</ol>"
    if isinstance(value, list):
        return html.escape(" · ".join(map(str, value))) or "<i>empty list</i>"
    return "<i>null</i>" if value is None else html.escape(str(value))


def mark(label: dict) -> str:
    return "checked" if label["checked"] else "<b class=todo>to check</b>"


ie = json.loads((LABELS / "ie_gold.json").read_text(encoding="utf-8"))
qa = [json.loads(line) for line in (LABELS / "qa_gold.jsonl").read_text(encoding="utf-8").splitlines()]
rows = "".join(
    f"<tr><td>{q['id']}<td>{mark(q)}<td>{q['type']}<td>{html.escape(q['question'])}<td>{html.escape(q['answer'])}"
    f"<td>{html.escape(' + '.join(' or '.join(w) for w in q['key_facts']) + ('; picks ' + q['choices'][0] if 'choices' in q else ''))}"
    "<td>" + ", ".join(f"<a href='#{s['resume_id']}'>{s['resume_id']} p{s['page']}</a>" for s in q["sources"])
    for q in qa
)
resumes = "".join(
    f"<h2 id='{name}'>{name}</h2><p>" + (f"{ie[name]['split']} · {mark(ie[name])}" if name in ie else "no field labels, used by questions only")
    + f"</p><section><div>{pictures(name)}</div><div>{show(ie[name]['fields']) if name in ie else ''}</div></section>"
    for name in FILES
)
output = ROOT / ".store" / "label_check.html"
output.parent.mkdir(exist_ok=True)
output.write_text(
    "<!doctype html><html lang=en><meta charset=utf-8><title>Label check</title><style>"
    "body{font:15px/1.45 sans-serif;margin:24px;color:#222;background:#fff}section{display:grid;grid-template-columns:1fr 1fr;gap:24px}"
    "img{width:100%;border:1px solid #bbb}td{border-bottom:1px solid #ddd;padding:6px;vertical-align:top}"
    "dl{display:grid;grid-template-columns:100px 1fr;margin:0;gap:2px 8px}dt{color:#666}dd{margin:0}li{margin-bottom:8px}"
    f".todo{{color:#b00020}}</style><h1>Label check</h1><h2>Questions</h2><table>{rows}</table>{resumes}</html>", encoding="utf-8")
print(output)
