"""Checks that the labels match the dataset. A person still has to judge whether they are right."""

import json
import re
import unicodedata
from collections import Counter

import fitz
import jsonschema
import pytest

from src.extract import MODEL_SCHEMA
from src.llm import ROOT
from src.load import list_resumes

FILES, IE, QA = {}, {}, []
for folder, labels in (("resumes", ROOT / "labels"), ("finance", ROOT / "labels" / "finance")):
    FILES |= list_resumes(ROOT / "data" / folder)
    IE |= json.loads((labels / "ie_gold.json").read_text(encoding="utf-8"))
    QA += [json.loads(line) for line in (labels / "qa_gold.jsonl").read_text(encoding="utf-8").splitlines()]
SOURCES = ROOT / "scripts" / "resumes.txt", ROOT / "scripts" / "finance.txt"


def squeeze(text):
    return "".join(text.split()).casefold()


def generated_pages():
    pages = {}
    for block in (b for path in SOURCES for b in re.split(r"^=== ", path.read_text(encoding="utf-8"), flags=re.M)[1:]):
        name = block.split("|")[0].strip()
        pages[name] = [squeeze(re.sub(r"^(- |\* )", "", page, flags=re.M)) for page in block.split("\n---\n")]
    return pages


PAGES = generated_pages()


def strings(value):
    if isinstance(value, str):
        yield value
    elif value:
        for item in value.values() if isinstance(value, dict) else value:
            yield from strings(item)


def test_dataset_meets_the_assignment():
    assert len(FILES) >= 20 and len(IE) >= 10 and len(QA) >= 20
    assert sum(not q["answerable"] for q in QA) >= 3
    assert Counter(label["split"] for label in IE.values())["test"] >= 4
    assert {label["input_type"] for label in IE.values()} == {"text", "scan", "image"}
    assert len({q["id"] for q in QA}) == len(QA)


@pytest.mark.parametrize("resume_id", IE)
def test_extraction_label(resume_id):
    label = IE[resume_id]
    jsonschema.validate(label["fields"], MODEL_SCHEMA)
    is_image = FILES[resume_id].suffix.lower() != ".pdf"
    has_text = any(page.get_text().strip() for page in fitz.open(FILES[resume_id]))
    assert label["input_type"] == ("image" if is_image else "text" if has_text else "scan")
    if resume_id in PAGES:
        text = "".join(PAGES[resume_id])
        assert [value for value in strings(label["fields"]) if squeeze(value) not in text] == []


@pytest.mark.parametrize("question", QA, ids=lambda q: q["id"])
def test_question_label(question):
    assert question["type"] in {"single", "multi", "count", "comparison", "job_fit", "unanswerable"}
    assert question["answerable"] == bool(question["sources"]) == bool(question["key_facts"])
    for source in question["sources"]:
        assert 1 <= source["page"] <= len(fitz.open(FILES[source["resume_id"]]))
        page = fitz.open(FILES[source["resume_id"]])[source["page"] - 1].get_text()
        # Scans have no text to compare with; their generated source has it.
        text = squeeze(page) if page.strip() else "".join(PAGES[source["resume_id"]])
        assert squeeze(source.get("evidence", "")) in unicodedata.normalize("NFKC", text)
    # Someone who only reads the expected answer must also find every key fact in it.
    for wordings in question["key_facts"]:
        assert any(squeeze(wording) in squeeze(question["answer"]) for wording in wordings), wordings
    # `choices` holds the right pick first, then the wrong ones. Comparisons always need it.
    assert "choices" in question or question["type"] != "comparison"
    if "choices" in question:
        assert question["answer"].startswith(question["choices"][0])
        if question["type"] == "comparison":
            assert all(name in question["question"] for name in question["choices"])
